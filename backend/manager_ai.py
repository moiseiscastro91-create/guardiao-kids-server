import csv
import io
import json
import re
import unicodedata
from collections import defaultdict
from datetime import datetime, timedelta, timezone


def _norm_title(text: str | None) -> str:
    s = unicodedata.normalize("NFD", str(text or "").strip().lower())
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _titles_match(a: str, b: str) -> bool:
    na, nb = _norm_title(a), _norm_title(b)
    if not na or not nb:
        return False
    if na == nb or na in nb or nb in na:
        return True
    wa = {w for w in na.split() if len(w) >= 3}
    wb = {w for w in nb.split() if len(w) >= 3}
    if not wa or not wb:
        return False
    inter = wa & wb
    return len(inter) >= max(1, min(len(wa), len(wb)))


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts)
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _cutoff_for_period(period: str) -> datetime | None:
    now = datetime.now(timezone.utc)
    if period == "7d":
        return now - timedelta(days=7)
    if period == "30d":
        return now - timedelta(days=30)
    return None


def is_balance_override_active(task_row) -> bool:
    override_ts = task_row["balance_override_until"] if "balance_override_until" in task_row.keys() else None
    dt = _parse_iso(override_ts)
    return dt is not None and datetime.now(timezone.utc) < dt


def compute_house_task_balance(conn, task_row, child_id: int) -> dict:
    """
    Calcula o equilíbrio entre irmãos para uma Tarefa da Casa.
    - Silencioso para o filho (o filho nunca vê escada nem aviso de redução).
    - Para o pai, calcula quantas vezes SEGUIDAS o mesmo filho fez sem o irmão fazer:
      1ª vez: 100% do tempo base
      2ª vez seguida: ~67% (arredondado, mínimo 1 min)
      3ª vez seguida: ~33% (arredondado, mínimo 1 min)
      4ª vez seguida: bloqueado para este filho até outro irmão fazer 1x (a menos que pai ative exceção).
    - Se houver revezamento (outro filho fez por último), reseta para 0 (100% do tempo base).
    """
    base_minutes = int(task_row["reward_minutes"])
    total_children = conn.execute("SELECT COUNT(*) AS cnt FROM children").fetchone()["cnt"]

    if task_row["assignment_mode"] != "house" or total_children < 2:
        return {
            "consecutive_count": 0,
            "next_occurrence_index": 1,
            "base_minutes": base_minutes,
            "suggested_minutes": base_minutes,
            "blocked_for_child": False,
            "override_active": False,
            "parent_hint": "",
        }

    # Histórico das execuções aprovadas desta tarefa (agrupa também tarefas avulsas com mesmo título!)
    task_title = task_row["title"] if "title" in task_row.keys() else ""
    all_approved = conn.execute(
        """
        SELECT s.child_id, s.task_id, t.title AS task_title
        FROM task_submissions s
        JOIN tasks t ON t.id = s.task_id
        WHERE s.status = 'approved'
        ORDER BY s.reviewed_at DESC, s.id DESC
        LIMIT 120
        """
    ).fetchall()
    history = [
        r for r in all_approved
        if r["task_id"] == task_row["id"] or _titles_match(r["task_title"], task_title)
    ][:20]

    consecutive = 0
    for row in history:
        if row["child_id"] == child_id:
            consecutive += 1
        else:
            # Outro irmão fez -> revezamento confirmado! Para de contar.
            break

    override_active = is_balance_override_active(task_row)
    child_row = conn.execute("SELECT name FROM children WHERE id = ?", (child_id,)).fetchone()
    child_name = child_row["name"] if child_row else "Este filho"
    other_rows = conn.execute("SELECT name FROM children WHERE id != ?", (child_id,)).fetchall()
    other_names = " / ".join(r["name"] for r in other_rows) or "o irmão"

    if consecutive == 0:
        suggested = base_minutes
        blocked = False
        hint = ""
    elif consecutive == 1:
        suggested = max(1, int(round(base_minutes * (2.0 / 3.0))))
        if suggested == base_minutes and base_minutes > 1:
            suggested = base_minutes - 1
        blocked = False
        hint = (
            f"💡 Gerente IA: {child_name} já fez '{task_row['title']}' 1x seguida sem {other_names} fazer. "
            f"Sugestão: reduzir para {suggested} min (padrão: {base_minutes} min)."
        )
    elif consecutive == 2:
        suggested = max(1, int(round(base_minutes * (1.0 / 3.0))))
        if suggested >= max(1, int(round(base_minutes * (2.0 / 3.0)))) and base_minutes > 2:
            suggested = max(1, int(round(base_minutes * (2.0 / 3.0))) - 1)
        blocked = False
        hint = (
            f"⚠ Gerente IA: {child_name} já fez '{task_row['title']}' 2x seguidas sem {other_names} fazer. "
            f"Sugestão: baixar para {suggested} min agora — na próxima será pausada para {child_name} até revezarem."
        )
    else:
        suggested = max(1, int(round(base_minutes * (1.0 / 3.0))))
        blocked = not override_active
        hint = (
            f"🛑 Gerente IA: {child_name} já fez '{task_row['title']}' {consecutive}x seguidas sem {other_names} fazer! "
            f"Tarefa travada para {child_name} até {other_names} fazer 1x (ou você liberar exceção hoje)."
            if blocked
            else f"ℹ Exceção ativa hoje para {child_name} ({consecutive}x seguidas)."
        )

    return {
        "consecutive_count": consecutive,
        "next_occurrence_index": consecutive + 1,
        "base_minutes": base_minutes,
        "suggested_minutes": suggested,
        "blocked_for_child": blocked,
        "override_active": override_active,
        "parent_hint": hint,
    }


def get_task_history_hint(conn, title: str, base_minutes: int = 30) -> dict:
    """
    Ideia #7: Quando o pai cria uma tarefa (especialmente avulsa / para os dois),
    o Gerente IA lembra quantas vezes cada filho já fez essa mesma tarefa (mesmo as já concluídas/sumidas!)
    e orienta quem deve ter preferência ou se vale ajustar os minutos.
    """
    clean_title = (title or "").strip()
    children = conn.execute("SELECT id, name FROM children ORDER BY id ASC").fetchall()
    if not clean_title or len(_norm_title(clean_title)) < 3:
        return {"has_history": False, "counts_by_child": [], "message": ""}

    cutoff_30d = datetime.now(timezone.utc) - timedelta(days=30)
    rows = conn.execute(
        """
        SELECT s.child_id, s.reviewed_at, s.is_duo, t.title AS task_title
        FROM task_submissions s
        JOIN tasks t ON t.id = s.task_id
        WHERE s.status = 'approved'
        ORDER BY s.reviewed_at DESC, s.id DESC
        LIMIT 200
        """
    ).fetchall()

    matched = [r for r in rows if _titles_match(r["task_title"], clean_title)]
    if not matched:
        return {
            "has_history": False,
            "counts_by_child": [{"child_id": c["id"], "name": c["name"], "count_30d": 0, "count_total": 0} for c in children],
            "message": f"ℹ Nenhum filho fez '{clean_title}' recentemente. Pode mandar normal ({base_minutes} min)!",
        }

    counts_30d: dict[int, int] = {c["id"]: 0 for c in children}
    counts_total: dict[int, int] = {c["id"]: 0 for c in children}
    names = {c["id"]: c["name"] for c in children}

    for r in matched:
        dt = _parse_iso(r["reviewed_at"])
        in_30d = dt is not None and dt >= cutoff_30d
        if r["is_duo"]:
            for cid in counts_total:
                counts_total[cid] += 1
                if in_30d:
                    counts_30d[cid] += 1
        elif r["child_id"] in counts_total:
            counts_total[r["child_id"]] += 1
            if in_30d:
                counts_30d[r["child_id"]] += 1

    last_cid = matched[0]["child_id"]
    last_name = names.get(last_cid, "")
    consec = 0
    for r in matched:
        if r["is_duo"]:
            break
        if r["child_id"] == last_cid:
            consec += 1
        else:
            break

    summary_parts = [f"{c['name']}: {counts_30d[c['id']]}x" for c in children]
    summary_str = " | ".join(summary_parts)

    advice = ""
    if len(children) >= 2:
        sorted_kids = sorted(children, key=lambda c: counts_30d[c["id"]])
        least_kid = sorted_kids[0]
        most_kid = sorted_kids[-1]
        diff = counts_30d[most_kid["id"]] - counts_30d[least_kid["id"]]
        if consec >= 3:
            advice = f" 🛑 {last_name} fez as últimas {consec} seguidas! Priorize {least_kid['name']} (pode até dar +{max(5, int(base_minutes * 0.25))} min de incentivo)."
        elif diff >= 2:
            advice = f" 💡 {most_kid['name']} tem feito bem mais esta tarefa — vale direcionar para {least_kid['name']} ou reduzir os minutos de {most_kid['name']}."
        else:
            advice = " ✅ Estão bem equilibrados nesta tarefa!"

    return {
        "has_history": True,
        "counts_by_child": [
            {
                "child_id": c["id"],
                "name": c["name"],
                "count_30d": counts_30d[c["id"]],
                "count_total": counts_total[c["id"]],
            }
            for c in children
        ],
        "last_child_name": last_name,
        "consecutive_last": consec,
        "message": f"🤖 Gerente IA — '{clean_title}' (30d): {summary_str}.{advice}",
    }


def get_study_advisor_hint(
    conn,
    child_id: int,
    subject: str,
    topic: str = "",
    base_minutes: int = 30,
) -> dict:
    """
    Aviso EM TEMPO REAL do Gerente IA na hora que o pai está criando uma atividade de Estudo.
    Analisa a taxa de acerto e o nível anterior (Fácil / Médio / Difícil) do filho nessa matéria/assunto
    e orienta nível de dificuldade, frequência e minutos.
    """
    child = conn.execute("SELECT name FROM children WHERE id = ?", (child_id,)).fetchone()
    child_name = child["name"] if child else "Filho"

    rows = conn.execute(
        """
        SELECT a.accuracy_pct, a.grading_json, q.subject, q.topic, q.difficulty, a.submitted_at
        FROM quiz_attempts a
        JOIN quizzes q ON q.id = a.quiz_id
        WHERE a.child_id = ?
        ORDER BY a.submitted_at DESC
        LIMIT 60
        """,
        (child_id,),
    ).fetchall()

    subj_low = (subject or "").strip().lower()
    topic_low = (topic or "").strip().lower()

    matching_scores: list[float] = []
    matching_diffs: list[str] = []
    skill_stats: dict[str, list[bool]] = defaultdict(list)

    for r in rows:
        if (r["subject"] or "").strip().lower() != subj_low:
            continue
        grading = json.loads(r["grading_json"] or "[]")
        for g in grading:
            tag = (g.get("skill_tag") or "").strip()
            if tag:
                skill_stats[tag].append(bool(g.get("is_correct")))

        diff_val = (r["difficulty"] or "medium").strip().lower()
        if diff_val not in ("easy", "medium", "hard"):
            diff_val = "medium"

        if topic_low:
            q_topic = (r["topic"] or "").strip().lower()
            topic_hits = [bool(g.get("is_correct")) for g in grading if topic_low in (g.get("skill_tag") or "").lower()]
            if topic_hits:
                matching_scores.append((sum(1 for h in topic_hits if h) / len(topic_hits)) * 100.0)
                matching_diffs.append(diff_val)
            elif topic_low in q_topic:
                matching_scores.append(float(r["accuracy_pct"] or 0.0))
                matching_diffs.append(diff_val)
        else:
            matching_scores.append(float(r["accuracy_pct"] or 0.0))
            matching_diffs.append(diff_val)

    diff_labels = {"easy": "Fácil", "medium": "Médio", "hard": "Difícil"}
    weak_alternatives = []
    for tag, results in skill_stats.items():
        if len(results) >= 2:
            pct = (sum(1 for x in results if x) / len(results)) * 100.0
            if pct < 65.0 and (not topic_low or topic_low not in tag.lower()):
                weak_alternatives.append((tag, round(pct, 1)))
    weak_alternatives.sort(key=lambda item: item[1])

    label = f"{subject} ({topic.strip()})" if topic.strip() else subject
    if not matching_scores:
        return {
            "status": "new",
            "color": "blue",
            "attempts_count": 0,
            "avg_accuracy_pct": None,
            "suggested_minutes": base_minutes,
            "frequency_advice": "normal",
            "last_difficulty": None,
            "recommended_difficulty": "easy",
            "recommended_difficulty_label": "Fácil",
            "message": f"ℹ Sem histórico de {child_name} em {label}. 🎯 Nível sugerido: FÁCIL (ou Médio para testar) • {base_minutes} min.",
            "weak_alternatives": [{"topic": t, "accuracy_pct": p} for t, p in weak_alternatives[:3]],
        }

    recent = matching_scores[:5]
    avg_pct = round(sum(recent) / len(recent), 1)
    last_diff = matching_diffs[0] if matching_diffs else "medium"

    if avg_pct >= 85.0:
        rec_diff = "medium" if last_diff == "easy" else "hard"
        rec_lbl = diff_labels[rec_diff]
        level_note = (
            f"🎯 SUBIR PARA {rec_lbl.upper()} (estava no {diff_labels[last_diff]} e dominou!)"
            if rec_diff != last_diff
            else "🎯 Manter no DIFÍCIL (já dominou o nível máximo — pode avançar de assunto!)"
        )
        suggested = max(5, int(round(base_minutes * 0.7)))
        alt_txt = ""
        if weak_alternatives:
            w_topic, w_pct = weak_alternatives[0]
            alt_txt = f" Dica: priorize '{w_topic}' ({w_pct:.0f}%)."
        return {
            "status": "mastered",
            "color": "green",
            "attempts_count": len(recent),
            "avg_accuracy_pct": avg_pct,
            "suggested_minutes": suggested,
            "frequency_advice": "reduce",
            "last_difficulty": last_diff,
            "recommended_difficulty": rec_diff,
            "recommended_difficulty_label": rec_lbl,
            "message": (
                f"🟢 {child_name} acertou {avg_pct:.0f}% em {label}. {level_note} "
                f"Sugestão: {suggested} min.{alt_txt}"
            ),
            "weak_alternatives": [{"topic": t, "accuracy_pct": p} for t, p in weak_alternatives[:3]],
        }

    if avg_pct < 65.0:
        rec_diff = "medium" if last_diff == "hard" else "easy"
        rec_lbl = diff_labels[rec_diff]
        level_note = (
            f"🎯 REDUZIR PARA {rec_lbl.upper()} (estava no {diff_labels[last_diff]}) para firmar a base!"
            if rec_diff != last_diff
            else "🎯 Manter no FÁCIL com mais prática para pegar segurança!"
        )
        suggested = min(180, int(round(base_minutes * 1.3)))
        return {
            "status": "struggling",
            "color": "red",
            "attempts_count": len(recent),
            "avg_accuracy_pct": avg_pct,
            "suggested_minutes": suggested,
            "frequency_advice": "increase",
            "last_difficulty": last_diff,
            "recommended_difficulty": rec_diff,
            "recommended_difficulty_label": rec_lbl,
            "message": (
                f"🔴 {child_name} está com dificuldade em {label} (média {avg_pct:.0f}%). {level_note} "
                f"Sugestão: aumentar frequência e dar {suggested} min de incentivo!"
            ),
            "weak_alternatives": [{"topic": t, "accuracy_pct": p} for t, p in weak_alternatives[:3]],
        }

    rec_diff = last_diff
    rec_lbl = diff_labels[rec_diff]
    return {
        "status": "evolving",
        "color": "yellow",
        "attempts_count": len(recent),
        "avg_accuracy_pct": avg_pct,
        "suggested_minutes": base_minutes,
        "frequency_advice": "maintain",
        "last_difficulty": last_diff,
        "recommended_difficulty": rec_diff,
        "recommended_difficulty_label": rec_lbl,
        "message": (
            f"🟡 {child_name} está evoluindo em {label} (média {avg_pct:.0f}%). "
            f"🎯 Manter no nível {rec_lbl.upper()} até passar de 85% • {base_minutes} min."
        ),
        "weak_alternatives": [{"topic": t, "accuracy_pct": p} for t, p in weak_alternatives[:3]],
    }


def build_full_report(conn, period: str = "30d") -> dict:
    """
    Monta o Relatório Geral + Orientações do Gerente IA para Gustavo, Arthur e família:
    - O que cada filho mais faz (tarefas domésticas + comparativo)
    - Desempenho nos estudos (semáforo por assunto + escritas + livros/páginas)
    - Frequência de treinos (futebol)
    - Extrato de tempo, penalidades (com motivos), castigos e alertas anti-burla
    - Gestor de Meta Mensal de Horas (avisa se liberou demais ou segurou demais!)
    """
    cutoff = _cutoff_for_period(period)
    cutoff_iso = cutoff.isoformat() if cutoff else "1970-01-01T00:00:00+00:00"

    ps = conn.execute("SELECT monthly_min_hours, monthly_max_hours FROM parent_settings WHERE id = 1").fetchone()
    min_h = int(ps["monthly_min_hours"] if ps else 25)
    max_h = int(ps["monthly_max_hours"] if ps else 50)

    children = conn.execute("SELECT * FROM children ORDER BY id ASC").fetchall()
    child_reports = []
    house_task_matrix: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    manager_actions: list[dict] = []

    projection_factor = 4.3 if period == "7d" else 1.0

    for c in children:
        cid = c["id"]
        cname = c["name"]

        # 1. Tarefas domésticas aprovadas
        t_rows = conn.execute(
            """
            SELECT s.awarded_minutes, t.title, t.assignment_mode
            FROM task_submissions s
            JOIN tasks t ON t.id = s.task_id
            WHERE (s.child_id = ? OR s.is_duo = 1)
              AND s.status = 'approved'
              AND COALESCE(s.reviewed_at, s.submitted_at) >= ?
            """,
            (cid, cutoff_iso),
        ).fetchall()
        tasks_by_title: dict[str, int] = defaultdict(int)
        task_minutes_earned = 0
        for r in t_rows:
            tasks_by_title[r["title"]] += 1
            task_minutes_earned += int(r["awarded_minutes"] or 0)
            if r["assignment_mode"] == "house":
                house_task_matrix[r["title"]][cname] += 1

        # 2. Estudos: Provas IA (semáforo por matéria/assunto)
        q_rows = conn.execute(
            """
            SELECT a.accuracy_pct, a.correct_count, a.total_count, a.awarded_minutes,
                   a.grading_json, a.status, q.subject, q.topic
            FROM quiz_attempts a
            JOIN quizzes q ON q.id = a.quiz_id
            WHERE a.child_id = ? AND a.submitted_at >= ?
            """,
            (cid, cutoff_iso),
        ).fetchall()

        subj_scores: dict[str, list[float]] = defaultdict(list)
        skill_results: dict[tuple[str, str], list[bool]] = defaultdict(list)
        study_minutes_earned = 0
        for r in q_rows:
            subj_scores[r["subject"]].append(float(r["accuracy_pct"] or 0.0))
            if r["status"] == "approved":
                study_minutes_earned += int(r["awarded_minutes"] or 0)
            for g in json.loads(r["grading_json"] or "[]"):
                tag = (g.get("skill_tag") or r["topic"] or r["subject"]).strip()
                skill_results[(r["subject"], tag)].append(bool(g.get("is_correct")))

        subjects_summary = []
        for subj, scores in subj_scores.items():
            avg = round(sum(scores) / len(scores), 1)
            subjects_summary.append({"subject": subj, "attempts": len(scores), "avg_accuracy_pct": avg})

        skills_semaphore = []
        for (subj, tag), hits in skill_results.items():
            avg = round((sum(1 for h in hits if h) / len(hits)) * 100.0, 1)
            if avg >= 85.0:
                status, color, advice = "mastered", "green", "Dominado — reduzir frequência e diminuir minutos"
            elif avg < 65.0:
                status, color, advice = "struggling", "red", "Dificuldade — aumentar frequência e aumentar minutos"
            else:
                status, color, advice = "evolving", "yellow", "Evoluindo — manter ritmo normal"
            skills_semaphore.append(
                {
                    "subject": subj,
                    "skill": tag,
                    "questions_answered": len(hits),
                    "accuracy_pct": avg,
                    "status": status,
                    "color": color,
                    "advice": advice,
                }
            )
            if status == "struggling" and len(hits) >= 2:
                manager_actions.append(
                    {
                        "type": "study_reinforce",
                        "priority": "high",
                        "child_id": cid,
                        "child_name": cname,
                        "subject": subj,
                        "topic": tag,
                        "suggested_minutes": 40,
                        "title": f"Reforçar {tag} ({subj}) com {cname}",
                        "reason": f"{cname} acertou {avg:.0f}% em {tag}. Aumente a frequência e ofereça +40 min de incentivo.",
                    }
                )
            elif status == "mastered" and len(hits) >= 3:
                manager_actions.append(
                    {
                        "type": "study_reduce",
                        "priority": "low",
                        "child_id": cid,
                        "child_name": cname,
                        "subject": subj,
                        "topic": tag,
                        "suggested_minutes": 15,
                        "title": f"Reduzir {tag} ({subj}) para {cname}",
                        "reason": f"{cname} domina {tag} ({avg:.0f}%). Reduza a frequência e diminua os minutos para 15 min.",
                    }
                )

        skills_semaphore.sort(key=lambda x: x["accuracy_pct"])

        # Escritas no caderno + Livros físicos
        writing_rows = conn.execute(
            """
            SELECT awarded_minutes FROM writing_submissions
            WHERE child_id = ? AND status = 'approved' AND COALESCE(reviewed_at, submitted_at) >= ?
            """,
            (cid, cutoff_iso),
        ).fetchall()
        writing_count = len(writing_rows)
        study_minutes_earned += sum(int(r["awarded_minutes"] or 0) for r in writing_rows)

        book_log_rows = conn.execute(
            """
            SELECT entry_type, from_page, to_page, awarded_minutes FROM book_logs
            WHERE child_id = ? AND status = 'approved' AND COALESCE(reviewed_at, submitted_at) >= ?
            """,
            (cid, cutoff_iso),
        ).fetchall()
        pages_read = sum(max(0, int(r["to_page"]) - int(r["from_page"])) for r in book_log_rows)
        books_completed = sum(1 for r in book_log_rows if r["entry_type"] == "final_summary")
        study_minutes_earned += sum(int(r["awarded_minutes"] or 0) for r in book_log_rows)

        # 3. Treinos (Futebol)
        tr_rows = conn.execute(
            """
            SELECT ts.awarded_minutes, tr.title
            FROM training_submissions ts
            JOIN trainings tr ON tr.id = ts.training_id
            WHERE (ts.child_id = ? OR ts.is_duo = 1)
              AND ts.status = 'approved'
              AND COALESCE(ts.reviewed_at, ts.submitted_at) >= ?
            """,
            (cid, cutoff_iso),
        ).fetchall()
        training_count = len(tr_rows)
        training_minutes_earned = sum(int(r["awarded_minutes"] or 0) for r in tr_rows)
        trainings_list = [r["title"] for r in tr_rows]

        # 4. Logs: Tempo ganho/perdido, penalidades com motivo, castigos e alertas anti-burla
        logs = conn.execute(
            "SELECT * FROM activity_logs WHERE child_id = ? AND created_at >= ? ORDER BY id DESC",
            (cid, cutoff_iso),
        ).fetchall()
        total_earned_min = 0
        penalties = []
        punishments_count = 0
        for lg in logs:
            delta_sec = int(lg["delta_seconds"] or 0)
            if delta_sec > 0 and lg["event_type"] != "child_created":
                total_earned_min += int(round(delta_sec / 60))
            elif delta_sec < 0:
                penalties.append(
                    {
                        "minutes": int(round(delta_sec / 60)),
                        "reason": lg["details"],
                        "at": lg["created_at"],
                    }
                )
            if lg["event_type"] == "punishment_on":
                punishments_count += 1

        alerts_count = conn.execute(
            "SELECT COUNT(*) AS cnt FROM tamper_alerts WHERE child_id = ? AND created_at >= ?",
            (cid, cutoff_iso),
        ).fetchone()["cnt"]

        # 5. Gestor de Meta Mensal de Horas
        earned_hours = round(total_earned_min / 60.0, 1)
        projected_monthly_hours = round(earned_hours * projection_factor, 1)
        if period == "all":
            goal_status = "info"
            goal_advice = f"{cname} acumulou {earned_hours}h ganhas no histórico total."
        elif projected_monthly_hours > max_h:
            goal_status = "too_high"
            goal_advice = (
                f"🔴 Ritmo alto para {cname}: ~{projected_monthly_hours}h/mês (sua meta é {min_h}h a {max_h}h/mês). "
                "Sugestão: reduza ~30% dos minutos nas tarefas mais repetidas e nos assuntos já dominados."
            )
            manager_actions.append(
                {
                    "type": "budget_reduce",
                    "priority": "high",
                    "child_id": cid,
                    "child_name": cname,
                    "title": f"Reduzir ritmo de horas de {cname} (~{projected_monthly_hours}h/mês)",
                    "reason": goal_advice,
                }
            )
        elif projected_monthly_hours < min_h:
            goal_status = "too_low"
            goal_advice = (
                f"🟡 Você segurou demais com {cname}: ~{projected_monthly_hours}h/mês (sua meta é {min_h}h a {max_h}h/mês). "
                "Sugestão: aumente os minutos das tarefas domésticas/estudos dele para encorajá-lo a participar mais."
            )
            manager_actions.append(
                {
                    "type": "budget_encourage",
                    "priority": "medium",
                    "child_id": cid,
                    "child_name": cname,
                    "title": f"Incentivar mais {cname} (~{projected_monthly_hours}h/mês)",
                    "reason": goal_advice,
                }
            )
        else:
            goal_status = "balanced"
            goal_advice = f"🟢 {cname} está dentro da faixa saudável (~{projected_monthly_hours}h/mês; meta {min_h}h–{max_h}h)."

        child_reports.append(
            {
                "child_id": cid,
                "child_name": cname,
                "remaining_minutes": int(round(int(c["remaining_seconds"]) / 60)),
                "tasks_completed_count": len(t_rows),
                "tasks_minutes_earned": task_minutes_earned,
                "tasks_by_title": dict(sorted(tasks_by_title.items(), key=lambda kv: kv[1], reverse=True)),
                "studies": {
                    "quizzes_count": len(q_rows),
                    "avg_accuracy_pct": round(
                        sum(float(r["accuracy_pct"] or 0) for r in q_rows) / len(q_rows), 1
                    ) if q_rows else None,
                    "subjects": subjects_summary,
                    "skills_semaphore": skills_semaphore,
                    "writings_approved": writing_count,
                    "pages_read": pages_read,
                    "books_completed": books_completed,
                    "minutes_earned": study_minutes_earned,
                },
                "trainings": {
                    "count": training_count,
                    "minutes_earned": training_minutes_earned,
                    "recent_titles": trainings_list[:10],
                },
                "time_and_discipline": {
                    "total_earned_minutes": total_earned_min,
                    "total_earned_hours": earned_hours,
                    "projected_monthly_hours": projected_monthly_hours,
                    "goal_status": goal_status,
                    "goal_advice": goal_advice,
                    "penalties_count": len(penalties),
                    "penalties": penalties[:15],
                    "punishments_count": punishments_count,
                    "tamper_alerts_count": alerts_count,
                },
            }
        )

    # Comparativo de equilíbrio entre os 2 irmãos (ex: Gustavo vs Arthur)
    if len(child_reports) >= 2:
        ordered_by_tasks = sorted(child_reports, key=lambda x: x["tasks_completed_count"], reverse=True)
        top_kid = ordered_by_tasks[0]
        low_kid = ordered_by_tasks[-1]
        if top_kid["tasks_completed_count"] - low_kid["tasks_completed_count"] >= 2:
            manager_actions.insert(
                0,
                {
                    "type": "encourage_sibling_tasks",
                    "priority": "high",
                    "child_id": low_kid["child_id"],
                    "child_name": low_kid["child_name"],
                    "title": f"Equilibrar tarefas: incentivar {low_kid['child_name']}",
                    "reason": (
                        f"{top_kid['child_name']} fez {top_kid['tasks_completed_count']} tarefas domésticas e "
                        f"{low_kid['child_name']} fez apenas {low_kid['tasks_completed_count']}. "
                        f"Sugestão: aumente um pouco o prêmio das tarefas para {low_kid['child_name']} ou crie tarefas pensadas para encorajá-lo."
                    ),
                },
            )

    return {
        "period": period,
        "monthly_goal_hours": {"min": min_h, "max": max_h},
        "children": child_reports,
        "house_tasks_comparison": {t: dict(counts) for t, counts in house_task_matrix.items()},
        "manager_actions": manager_actions,
    }


def export_report_csv(report: dict) -> str:
    """Gera CSV com BOM UTF-8 pronto para abrir direto no Excel do PC."""
    buf = io.StringIO()
    buf.write("\ufeff")
    w = csv.writer(buf, delimiter=";")

    w.writerow(["RELATORIO GUARDIAO KIDS", f"Periodo: {report['period']}", f"Meta mensal: {report['monthly_goal_hours']['min']}h a {report['monthly_goal_hours']['max']}h"])
    w.writerow([])
    w.writerow([
        "Filho", "Tarefas Feitas", "Horas Ganhas", "Ritmo Mensal (h)",
        "Status Meta", "Media Estudos (%)", "Escritas Caderno",
        "Paginas Lidas", "Livros Concluidos", "Treinos Futebol",
        "Penalidades", "Castigos", "Alertas Anti-Burla",
    ])
    for c in report["children"]:
        td = c["time_and_discipline"]
        st = c["studies"]
        w.writerow([
            c["child_name"],
            c["tasks_completed_count"],
            td["total_earned_hours"],
            td["projected_monthly_hours"],
            td["goal_status"],
            st["avg_accuracy_pct"] if st["avg_accuracy_pct"] is not None else "-",
            st["writings_approved"],
            st["pages_read"],
            st["books_completed"],
            c["trainings"]["count"],
            td["penalties_count"],
            td["punishments_count"],
            td["tamper_alerts_count"],
        ])

    w.writerow([])
    w.writerow(["ORIENTACOES DO GERENTE IA"])
    w.writerow(["Prioridade", "Filho", "Orientacao", "Detalhe"])
    for act in report["manager_actions"]:
        w.writerow([act.get("priority", ""), act.get("child_name", ""), act.get("title", ""), act.get("reason", "")])

    return buf.getvalue()
