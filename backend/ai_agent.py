import base64
import json
import os
import random
import re
import unicodedata
import urllib.error
import urllib.request
from typing import Any


# ==============================================================================
# Utilitários de normalização e extração segura de JSON
# ==============================================================================

def _norm(text: str) -> str:
    s = unicodedata.normalize("NFD", str(text or "").strip().lower())
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = re.sub(r"[^a-z0-9,.\-/ ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _extract_json(text: str) -> Any:
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        start_obj = raw.find("{")
        start_arr = raw.find("[")
        starts = [i for i in (start_obj, start_arr) if i != -1]
        if not starts:
            raise ValueError("Resposta da IA não contém JSON válido")
        start = min(starts)
        end = raw.rfind("}") if raw[start] == "{" else raw.rfind("]")
        if end <= start:
            raise ValueError("JSON incompleto na resposta da IA")
        return json.loads(raw[start : end + 1])


def _http_json(url: str, payload: dict | None = None, headers: dict | None = None, timeout: int = 45) -> dict:
    req_headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if headers:
        req_headers.update(headers)
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=req_headers, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


# ==============================================================================
# Chamadas aos provedores de IA (Gemini, Ollama, OpenAI/Groq)
# ==============================================================================

def _effective_gemini_key(settings: dict) -> str:
    return ((settings.get("gemini_api_key") or "").strip() or os.environ.get("GEMINI_API_KEY", "").strip())


def _call_gemini(
    settings: dict,
    prompt: str,
    image_bytes: bytes | None = None,
    image_mime: str = "image/jpeg",
) -> str:
    api_key = _effective_gemini_key(settings)
    if not api_key:
        raise RuntimeError("Chave Gemini não configurada")
    model = (settings.get("gemini_model") or "gemini-3.5-flash-lite").strip()
    if model in ("gemini-2.5-flash", "gemini-2.0-flash"):
        model = "gemini-3.5-flash-lite"
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    parts_req: list[dict] = [{"text": prompt}]
    if image_bytes:
        parts_req.append(
            {
                "inlineData": {
                    "mimeType": image_mime or "image/jpeg",
                    "data": base64.b64encode(image_bytes).decode("ascii"),
                }
            }
        )
    payload = {
        "contents": [{"parts": parts_req}],
        "generationConfig": {
            "temperature": 0.4,
            "responseMimeType": "application/json",
        },
    }
    data = _http_json(url, payload=payload, timeout=75)
    candidates = data.get("candidates") or []
    if not candidates:
        raise RuntimeError("Gemini não retornou resposta")
    parts = candidates[0].get("content", {}).get("parts") or []
    return "".join(p.get("text", "") for p in parts if not p.get("thought"))


def _call_ollama(settings: dict, prompt: str) -> str:
    base_url = (settings.get("ollama_url") or "http://127.0.0.1:11434").strip().rstrip("/")
    model = (settings.get("ollama_model") or "llama3.2").strip()
    payload = {
        "model": model,
        "format": "json",
        "stream": False,
        "messages": [
            {"role": "system", "content": "Você é um professor brasileiro carinhoso que explica tudo de forma simples para crianças de 9 anos (BNCC). Responda SEMPRE em JSON válido em Português do Brasil."},
            {"role": "user", "content": prompt},
        ],
    }
    data = _http_json(f"{base_url}/api/chat", payload=payload, timeout=90)
    return data.get("message", {}).get("content", "")


def _call_openai_compat(
    settings: dict,
    prompt: str,
    image_bytes: bytes | None = None,
    image_mime: str = "image/jpeg",
) -> str:
    base_url = (settings.get("openai_base_url") or "https://api.groq.com/openai/v1").strip().rstrip("/")
    api_key = (settings.get("openai_api_key") or "").strip()
    model = (settings.get("openai_model") or "llama-3.3-70b-versatile").strip()
    if not api_key:
        raise RuntimeError("Chave OpenAI/Groq não configurada")
    if image_bytes:
        b64 = base64.b64encode(image_bytes).decode("ascii")
        user_content: Any = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:{image_mime or 'image/jpeg'};base64,{b64}"}},
        ]
    else:
        user_content = prompt
    payload = {
        "model": model,
        "temperature": 0.4,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": "Você é um professor brasileiro carinhoso que explica tudo de forma simples para crianças de 9 anos (BNCC). Responda SEMPRE em JSON válido em Português do Brasil."},
            {"role": "user", "content": user_content},
        ],
    }
    data = _http_json(
        f"{base_url}/chat/completions",
        payload=payload,
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=75,
    )
    return data["choices"][0]["message"]["content"]


def list_ollama_models(ollama_url: str) -> list[str]:
    base = (ollama_url or "http://127.0.0.1:11434").strip().rstrip("/")
    try:
        data = _http_json(f"{base}/api/tags", timeout=3)
        return [m.get("name", "") for m in data.get("models", []) if m.get("name")]
    except Exception:
        return []


def test_ai_connection(settings: dict) -> dict:
    provider = settings.get("provider", "auto")
    ollama_models = list_ollama_models(settings.get("ollama_url", "http://127.0.0.1:11434"))
    probe_prompt = 'Responda exatamente com este JSON: {"ok": true, "msg": "Agente IA pronto"}'

    if provider == "offline":
        return {
            "ok": True,
            "active_provider": "offline",
            "message": "Modo Offline Inteligente ativo (gera e corrige Matemática, Português e outras matérias sem chave de API).",
            "ollama_models": ollama_models,
        }

    order = [provider] if provider in ("gemini", "ollama", "openai_compat") else ["gemini", "ollama", "openai_compat"]
    errors = []
    for p in order:
        try:
            if p == "gemini":
                if not _effective_gemini_key(settings):
                    raise RuntimeError("sem chave configurada")
                _call_gemini(settings, probe_prompt)
            elif p == "ollama":
                _call_ollama(settings, probe_prompt)
            elif p == "openai_compat":
                if not settings.get("openai_api_key"):
                    raise RuntimeError("sem chave configurada")
                _call_openai_compat(settings, probe_prompt)
            return {
                "ok": True,
                "active_provider": p,
                "message": f"Conexão confirmada com {p.upper()}!",
                "ollama_models": ollama_models,
            }
        except Exception as exc:
            errors.append(f"{p}: {exc}")

    return {
        "ok": provider == "auto",
        "active_provider": "offline" if provider == "auto" else provider,
        "message": (
            "Nenhum motor externo respondeu — usando Modo Offline de reserva. Detalhes: " + " | ".join(errors)
            if provider == "auto"
            else "Falha na conexão: " + " | ".join(errors)
        ),
        "ollama_models": ollama_models,
    }


def _invoke_llm(
    settings: dict,
    prompt: str,
    image_bytes: bytes | None = None,
    image_mime: str = "image/jpeg",
) -> tuple[str | None, str]:
    provider = settings.get("provider", "auto")
    if provider == "offline":
        return None, "offline"

    order = [provider] if provider in ("gemini", "ollama", "openai_compat") else ["gemini", "ollama", "openai_compat"]
    for p in order:
        try:
            if p == "gemini" and _effective_gemini_key(settings):
                return _call_gemini(settings, prompt, image_bytes=image_bytes, image_mime=image_mime), "gemini"
            if p == "ollama" and not image_bytes:
                return _call_ollama(settings, prompt), "ollama"
            if p == "openai_compat" and settings.get("openai_api_key"):
                return _call_openai_compat(settings, prompt, image_bytes=image_bytes, image_mime=image_mime), "openai_compat"
        except Exception:
            continue
    return None, "offline"


# ==============================================================================
# Gerador Offline Inteligente (Matemática + Português + Geral, calibrado por série)
# ==============================================================================

def _parse_grade_number(grade_level: str) -> int:
    m = re.search(r"(\d+)", grade_level or "")
    if m:
        return int(m.group(1))
    low = (grade_level or "").lower()
    if "medio" in low or "médio" in low:
        return 10
    return 5


def _make_mc_options(correct: str, distractors: list[str]) -> tuple[list[str], str]:
    uniq = []
    for d in distractors:
        ds = str(d)
        if ds != str(correct) and ds not in uniq:
            uniq.append(ds)
    while len(uniq) < 3:
        uniq.append(str(random.randint(1, 99)))
    opts = [str(correct)] + uniq[:3]
    random.shuffle(opts)
    letters = ["A", "B", "C", "D"]
    labeled = [f"{letters[i]}) {opts[i]}" for i in range(4)]
    correct_letter = letters[opts.index(str(correct))]
    return labeled, correct_letter


def _offline_math_question(idx: int, grade: int, qtype: str, topic: str) -> dict:
    topic_low = _norm(topic)
    kinds: list[str] = []

    # Respeita ESTRITAMENTE o assunto (ou combinação de assuntos) pedido pelo responsável
    if topic_low:
        if any(k in topic_low for k in ("soma", "adicao", "mais", "acrescent")):
            if grade <= 2:
                kinds.extend(["add_easy", "add_word"])
            else:
                kinds.extend(["add_med", "add_word", "add_easy"])
        if any(k in topic_low for k in ("subtra", "menos", "diminu", "tirar", "diferenca")):
            if grade <= 2:
                kinds.extend(["sub_easy", "sub_word"])
            else:
                kinds.extend(["sub_med", "sub_word", "sub_easy"])
        if any(k in topic_low for k in ("tabuada", "multiplic", "vezes", "produto")):
            kinds.extend(["mul", "mul_word"])
        if any(k in topic_low for k in ("divis", "divid", "repart")):
            kinds.extend(["div", "div_word"])
        if "frac" in topic_low:
            kinds.append("frac")
        if "porcent" in topic_low or "%" in topic:
            kinds.append("percent")
        if any(k in topic_low for k in ("equac", "algebr", "incognita")):
            kinds.append("eq1")
        if "express" in topic_low:
            kinds.append("expr")
        if "potenc" in topic_low:
            kinds.append("pow")

    if not kinds:
        if grade <= 2:
            kinds = ["add_easy", "sub_easy", "add_word", "sub_word"]
        elif grade <= 4:
            kinds = ["add_med", "sub_med", "mul", "div", "add_word", "sub_word", "mul_word"]
        elif grade <= 6:
            kinds = ["mul", "div", "expr", "frac", "percent", "mul_word", "div_word"]
        else:
            kinds = ["expr", "frac", "percent", "eq1", "pow", "mul_word"]

    # Detecta tabuada específica (ex: "tabuada do 7")
    fixed_tabuada = None
    m_tab = re.search(r"tabuada\s+(?:do|da|de)?\s*(\d+)", topic_low)
    if m_tab:
        fixed_tabuada = max(2, min(12, int(m_tab.group(1))))

    kind = kinds[(idx - 1) % len(kinds)]

    if kind == "add_easy":
        a, b = random.randint(4, 29), random.randint(3, 29)
        ans = a + b
        prompt = f"Quanto é {a} + {b}?"
        expl = f"Somando {a} com {b}, obtemos {ans}."
        skill = "Adição"
        dist = [ans + 1, max(1, ans - 1), ans + 10]
    elif kind == "sub_easy":
        a = random.randint(15, 49)
        b = random.randint(4, a - 2)
        ans = a - b
        prompt = f"Quanto é {a} - {b}?"
        expl = f"Subtraindo {b} de {a}, resta {ans}."
        skill = "Subtração"
        dist = [ans + 2, max(1, ans - 2), ans + 1]
    elif kind == "add_med":
        a, b = random.randint(35, 390), random.randint(25, 340)
        ans = a + b
        prompt = f"Calcule o resultado de {a} + {b}."
        expl = f"{a} + {b} = {ans}."
        skill = "Adição"
        dist = [ans + 10, max(1, ans - 10), ans + 2]
    elif kind == "sub_med":
        a = random.randint(120, 480)
        b = random.randint(35, a - 15)
        ans = a - b
        prompt = f"Qual é o resultado de {a} - {b}?"
        expl = f"Fazendo {a} - {b}, encontramos {ans}."
        skill = "Subtração"
        dist = [ans + 10, max(1, ans - 10), ans + 1]
    elif kind == "sub_word":
        a = random.randint(25, 95)
        b = random.randint(6, a - 5)
        ans = a - b
        nome = random.choice(["Lucas", "Sofia", "Pedro", "Clara", "Miguel"])
        item = random.choice(["figurinhas", "lápis", "adesivos", "bolinhas"])
        prompt = f"{nome} tinha {a} {item} e deu {b} para um amigo. Com quantas ficou?"
        expl = f"Subtraindo o que deu: {a} - {b} = {ans}."
        skill = "Problemas de Subtração"
        dist = [ans + 2, max(1, ans - 2), a + b]
    elif kind == "mul":
        a = fixed_tabuada if fixed_tabuada else random.randint(3, 9 if grade <= 4 else 12)
        b = random.randint(2, 10 if fixed_tabuada else (9 if grade <= 4 else 12))
        ans = a * b
        prompt = f"Quanto é {a} × {b}?"
        expl = f"Na multiplicação, {a} vezes {b} é igual a {ans}."
        skill = "Multiplicação"
        dist = [ans + a, max(1, ans - b), ans + b]
    elif kind == "div":
        b = random.randint(2, 9 if grade <= 5 else 12)
        ans = random.randint(3, 12 if grade <= 5 else 18)
        a = b * ans
        prompt = f"Quanto é {a} ÷ {b}?"
        expl = f"Como {b} × {ans} = {a}, então {a} ÷ {b} = {ans}."
        skill = "Divisão"
        dist = [ans + 1, max(1, ans - 1), ans + 2]
    elif kind == "add_word":
        a, b = random.randint(12, 68), random.randint(8, 45)
        ans = a + b
        nome = random.choice(["Lucas", "Sofia", "Pedro", "Clara", "Miguel"])
        item = random.choice(["figurinhas", "lápis", "livros", "bolinhas"])
        prompt = f"{nome} tinha {a} {item} e ganhou mais {b}. Com quantas ficou no total?"
        expl = f"Somando as quantidades: {a} + {b} = {ans}."
        skill = "Problemas de Adição"
        dist = [ans + 2, max(1, ans - 2), abs(a - b)]
    elif kind == "mul_word":
        caixas = fixed_tabuada if fixed_tabuada else random.randint(3, 9)
        por_caixa = random.randint(4, 10)
        ans = caixas * por_caixa
        prompt = f"Uma escola comprou {caixas} caixas com {por_caixa} cadernos em cada uma. Quantos cadernos foram comprados ao todo?"
        expl = f"Multiplicando {caixas} × {por_caixa} = {ans} cadernos."
        skill = "Problemas de Multiplicação"
        dist = [ans + por_caixa, caixas + por_caixa, max(1, ans - caixas)]
    elif kind == "div_word":
        amigos = random.randint(3, 8)
        cada = random.randint(4, 15)
        total = amigos * cada
        ans = cada
        prompt = f"{total} balas serão divididas igualmente entre {amigos} amigos. Quantas balas cada um vai receber?"
        expl = f"Dividindo {total} ÷ {amigos} = {ans} balas para cada amigo."
        skill = "Problemas de Divisão"
        dist = [ans + 1, max(1, ans - 1), ans + 2]
    elif kind == "expr":
        a, b, c = random.randint(4, 18), random.randint(2, 9), random.randint(2, 8)
        ans = a + b * c
        prompt = f"Resolva a expressão respeitando a ordem das operações: {a} + {b} × {c}"
        expl = f"Primeiro resolvemos a multiplicação ({b} × {c} = {b * c}), depois somamos {a}: {a} + {b * c} = {ans}."
        skill = "Expressões Numéricas"
        dist = [(a + b) * c, ans + 2, max(1, ans - b)]
    elif kind == "frac":
        denom = random.choice([2, 4, 5, 10])
        num = random.randint(1, denom - 1)
        base = denom * random.randint(3, 12)
        ans = (base // denom) * num
        prompt = f"Quanto vale {num}/{denom} de {base}?"
        expl = f"Dividimos {base} por {denom} (= {base // denom}) e multiplicamos por {num}: resultado {ans}."
        skill = "Frações"
        dist = [base // denom if num > 1 else ans + denom, ans + num, max(1, ans - denom)]
    elif kind == "percent":
        pct = random.choice([10, 20, 25, 50])
        base = random.choice([40, 60, 80, 100, 120, 200, 300])
        ans = (base * pct) // 100
        prompt = f"Quanto é {pct}% de {base}?"
        expl = f"{pct}% de {base} = ({pct} × {base}) ÷ 100 = {ans}."
        skill = "Porcentagem"
        dist = [ans + 10, max(1, ans // 2), ans * 2]
    elif kind == "pow":
        base = random.randint(2, 9)
        exp = 2 if base > 4 else random.choice([2, 3])
        ans = base ** exp
        prompt = f"Qual é o valor de {base}^{exp} ({base} elevado a {exp})?"
        expl = f"{base}^{exp} = {' × '.join([str(base)] * exp)} = {ans}."
        skill = "Potenciação"
        dist = [base * exp, ans + base, max(1, ans - base)]
    else:  # eq1
        x = random.randint(2, 14)
        a = random.randint(2, 6)
        b = random.randint(3, 20)
        rhs = a * x + b
        ans = x
        prompt = f"Descubra o valor de x na equação: {a}x + {b} = {rhs}"
        expl = f"Subtraindo {b} dos dois lados: {a}x = {rhs - b}. Dividindo por {a}: x = {ans}."
        skill = "Equação do 1º grau"
        dist = [ans + 1, max(1, ans - 1), ans + 2]

    if qtype == "multiple_choice":
        options, letter = _make_mc_options(str(ans), [str(d) for d in dist])
        return {
            "id": idx,
            "type": "mc",
            "prompt": prompt,
            "options": options,
            "correct_answer": letter,
            "correct_display": f"{letter}) {ans}",
            "accepted_answers": [letter, str(ans)],
            "explanation": expl,
            "skill_tag": skill,
        }
    return {
        "id": idx,
        "type": "open",
        "prompt": prompt + " (Digite apenas o número final)",
        "options": [],
        "correct_answer": str(ans),
        "correct_display": str(ans),
        "accepted_answers": [str(ans)],
        "explanation": expl,
        "skill_tag": skill,
    }


PORTUGUESE_BANK = [
    ("mc", "Ortografia", "Qual frase está escrita corretamente?", ["A casa é muito bonita.", "A caza é muito bonita.", "A kasa é muito bonita.", "A cassa é muito bonita."], 0, "A palavra 'casa' se escreve com S."),
    ("mc", "Uso dos Porquês", "Complete corretamente: '___ você não foi à escola ontem?'", ["Por que", "Porque", "Porquê", "Por quê"], 0, "No início de perguntas usamos 'Por que' separado e sem acento."),
    ("mc", "Uso dos Porquês", "Complete corretamente: 'Fui dormir cedo ___ estava cansado.'", ["porque", "por que", "por quê", "porquê"], 0, "Em respostas e explicações usamos 'porque' junto e sem acento."),
    ("mc", "Acentuação", "Qual das palavras abaixo é uma proparoxítona (e por isso leva acento)?", ["lâmpada", "cafezinho", "janela", "caderno"], 0, "Toda proparoxítona (antepenúltima sílaba tônica) é acentuada: LÂM-pa-da."),
    ("mc", "Classes Gramaticais", "Na frase 'O cachorro alegre correu no parque', a palavra 'alegre' é:", ["Adjetivo", "Verbo", "Substantivo", "Pronome"], 0, "Adjetivo é a palavra que dá qualidade ou característica ao substantivo."),
    ("mc", "Classes Gramaticais", "Na frase 'Os alunos estudaram bastante', qual palavra é o VERBO?", ["estudaram", "alunos", "bastante", "os"], 0, "Verbo indica ação, estado ou fenômeno — aqui é 'estudaram'."),
    ("mc", "Concordância", "Qual frase apresenta concordância verbal correta?", ["Os meninos jogaram futebol.", "Os meninos jogou futebol.", "O menino jogaram futebol.", "As meninas brincou juntas."], 0, "O verbo deve concordar com o sujeito no plural: 'Os meninos jogaram'."),
    ("mc", "Ortografia", "Assinale a palavra escrita CORRETAMENTE:", ["exceção", "ecessão", "excessão", "exessão"], 0, "'Exceção' se escreve com X, C e Ç."),
    ("mc", "Sinônimos", "Qual palavra é sinônimo (tem sentido parecido) de 'corajoso'?", ["valente", "medroso", "lento", "silencioso"], 0, "'Valente' tem o mesmo sentido de 'corajoso'."),
    ("mc", "Antônimos", "Qual é o antônimo (sentido contrário) de 'generoso'?", ["egoísta", "bondoso", "educado", "rápido"], 0, "O contrário de generoso é egoísta."),
    ("mc", "Pontuação", "Qual sinal de pontuação usamos no final de uma pergunta direta?", ["Ponto de interrogação (?)", "Ponto final (.)", "Vírgula (,)", "Dois-pontos (:)"], 0, "Perguntas diretas terminam com ponto de interrogação (?)."),
    ("mc", "Ortografia", "Complete: 'Ele ___ toda a tarefa antes de brincar.'", ["fez", "fes", "feiz", "feis"], 0, "O passado do verbo fazer na 3ª pessoa é 'fez' com Z."),
    ("mc", "Plural", "Qual é o plural correto da palavra 'pão'?", ["pães", "pãos", "pões", "paes"], 0, "O plural de 'pão' é 'pães'."),
    ("mc", "Interpretação", "Leia: 'Apesar da chuva forte, Mariana foi ao treino.' O que Mariana fez?", ["Foi ao treino mesmo chovendo", "Ficou em casa dormindo", "Cancelou o treino", "Esperou fazer sol no dia seguinte"], 0, "'Apesar da chuva' indica que ela foi mesmo assim."),
    ("mc", "Ortografia", "Complete corretamente: 'Daqui a pouco ___ começar o filme.'", ["vai", "vão", "vamu", "vou"], 0, "O filme (singular) concorda com 'vai'."),
    ("mc", "Tempos Verbais", "Em qual tempo está o verbo na frase 'Amanhã viajaremos para a praia'?", ["Futuro", "Presente", "Passado", "Infinitivo"], 0, "'Viajaremos' indica algo que ainda vai acontecer (futuro)."),
    ("open", "Plural", "Escreva o plural correto da palavra 'animal'.", ["animais"], 0, "Palavras terminadas em -al fazem plural em -ais: animais."),
    ("open", "Antônimos", "Escreva o antônimo (contrário) da palavra 'claro'.", ["escuro"], 0, "O contrário de claro é escuro."),
    ("open", "Acentuação", "Reescreva colocando o acento correto na palavra: 'arvore'.", ["árvore"], 0, "'Árvore' é proparoxítona e leva acento agudo no A."),
    ("open", "Classes Gramaticais", "Na frase 'Pedro leu um livro interessante', escreva qual palavra é o VERBO.", ["leu"], 0, "A ação da frase é 'leu' (verbo ler)."),
    ("open", "Uso dos Porquês", "Complete a frase com o porquê correto: 'Não fui à festa ______ fiquei doente.'", ["porque"], 0, "Em explicações usamos 'porque' junto e sem acento."),
    ("open", "Ortografia", "Complete com S ou Z: 'be__ouro' (escreva a palavra completa).", ["besouro"], 0, "'Besouro' se escreve com S."),
    ("open", "Plural", "Escreva o plural correto da palavra 'coração'.", ["corações", "coracoes"], 0, "O plural de coração é corações."),
    ("open", "Sinônimos", "Escreva um sinônimo simples para 'feliz' (ex: alegre ou contente).", ["alegre", "contente", "satisfeito", "radiante"], 0, "Palavras como 'alegre' e 'contente' são sinônimos de feliz."),
]


GENERAL_BANK = [
    ("Ciências", "mc", "Sistema Solar", "Qual é o planeta mais próximo do Sol?", ["Mercúrio", "Vênus", "Marte", "Terra"], 0, "Mercúrio é o primeiro planeta do Sistema Solar."),
    ("Ciências", "mc", "Corpo Humano", "Qual órgão é responsável por bombear o sangue pelo corpo?", ["Coração", "Pulmão", "Estômago", "Fígado"], 0, "O coração bombeia sangue para todo o organismo."),
    ("Ciências", "mc", "Fotossíntese", "De que as plantas precisam para fazer fotossíntese?", ["Luz solar, água e gás carbônico", "Apenas terra seca", "Sal e açúcar", "Somente vento"], 0, "Na fotossíntese, plantas usam luz, água e CO₂ para produzir alimento."),
    ("Ciências", "open", "Estados da Água", "Quando a água líquida congela no freezer, ela passa para qual estado físico?", ["sólido", "solido"], 0, "O gelo é a água no estado sólido."),
    ("Geografia", "mc", "Brasil", "Qual é a capital do Brasil?", ["Brasília", "Rio de Janeiro", "São Paulo", "Salvador"], 0, "Brasília é a capital federal do Brasil desde 1960."),
    ("Geografia", "mc", "Continentes", "Em qual continente fica o Brasil?", ["América do Sul", "Europa", "África", "Ásia"], 0, "O Brasil fica na América do Sul."),
    ("Geografia", "open", "Pontos Cardeais", "Em qual ponto cardeal o Sol nasce todos os dias?", ["leste", "nascente"], 0, "O Sol nasce no Leste e se põe no Oeste."),
    ("História", "mc", "Brasil", "Em que ano ocorreu a Proclamação da Independência do Brasil?", ["1822", "1500", "1889", "1945"], 0, "A Independência do Brasil foi proclamada em 7 de setembro de 1822."),
    ("Inglês", "mc", "Vocabulário", "Como se diz 'escola' em inglês?", ["school", "book", "house", "water"], 0, "'School' significa escola em inglês."),
    ("Inglês", "open", "Vocabulário", "Escreva em inglês a cor 'azul'.", ["blue"], 0, "Azul em inglês é 'blue'."),
]


OFFLINE_READING_PASSAGES = [
    {
        "title": "O Treino de Sábado",
        "passage": (
            "No sábado de manhã, Lucas e seu irmão Pedro acordaram cedo para treinar futebol no campinho da praça. "
            "Eles levaram duas garrafas de água, uma bola nova e quatro cones laranjas. "
            "Durante trinta minutos, praticaram passes curtos com a perna esquerda e chutes no canto do gol. "
            "No final, voltaram cansados, mas felizes porque conseguiram acertar quase todos os passes sem deixar a bola escapar."
        ),
        "questions": [
            ("mc", "Interpretação", "Onde Lucas e Pedro foram treinar futebol?", ["No campinho da praça", "Na quadra da escola", "Na praia", "No quintal do vizinho"], 0, "No começo do texto diz que eles foram para o campinho da praça!"),
            ("mc", "Interpretação", "Quanto tempo eles praticaram passes curtos?", ["Trinta minutos", "Duas horas", "Dez minutos", "Cinco minutos"], 0, "Olha no texto: 'Durante trinta minutos, praticaram passes curtos'."),
            ("open", "Interpretação", "Quantos cones laranjas os irmãos levaram para o treino?", ["4", "quatro"], 0, "O texto conta que eles levaram quatro cones laranjas!"),
            ("mc", "Interpretação", "Com qual perna eles praticaram os passes curtos?", ["Perna esquerda", "Só com a cabeça", "Apenas com o peito", "Com o joelho"], 0, "No texto está escrito que eles treinaram passes curtos com a perna esquerda."),
            ("open", "Interpretação", "Como os dois irmãos se sentiram no final do treino?", ["felizes", "cansados e felizes", "contentes"], 0, "No final do texto diz que voltaram cansados, mas felizes!"),
        ],
    },
    {
        "title": "A Viagem das Formigas",
        "passage": (
            "No jardim atrás da casa, uma fila bem organizada de formigas carregava migalhas de pão e pedacinhos de folhas verdes. "
            "Mesmo sendo muito pequenas, elas trabalham em equipe para guardar comida antes de chegar o inverno frio. "
            "Cada formiga ajuda a outra seguindo um caminho marcado por um cheirinho especial que só elas conseguem sentir."
        ),
        "questions": [
            ("mc", "Interpretação", "Por que as formigas trabalham em equipe guardando comida?", ["Para se preparar antes do inverno frio", "Para fazer uma festa à noite", "Porque não gostam de pão", "Para brincar de corrida"], 0, "O texto explica que elas guardam comida antes de chegar o inverno frio!"),
            ("mc", "Interpretação", "Como as formigas sabem qual caminho seguir na fila?", ["Por um cheirinho especial que só elas sentem", "Usando um mapa de papel", "Olhando as nuvens no céu", "Perguntando aos passarinhos"], 0, "Bem legal né? Elas seguem um cheirinho especial que marcam no caminho!"),
            ("open", "Interpretação", "Onde ficava a fila de formigas mencionada no texto?", ["no jardim", "jardim", "jardim atras da casa"], 0, "Logo na primeira frase diz: 'No jardim atrás da casa'!"),
        ],
    },
]


def _generate_offline_quiz(
    subject: str,
    grade_level: str,
    topic: str,
    count: int,
    question_format: str,
    difficulty: str = "medium",
    include_reading_passage: bool = False,
    avoid_prompts: list[str] | None = None,
) -> tuple[list[dict], str]:
    base_grade = _parse_grade_number(grade_level)
    # Ajusta nível conforme dificuldade escolhida (Fácil / Médio / Difícil)
    if difficulty == "easy":
        grade = max(1, base_grade - 2)
    elif difficulty == "hard":
        grade = min(10, base_grade + 2)
    else:
        grade = base_grade

    avoid_set = {_norm(p) for p in (avoid_prompts or [])}
    subj_low = _norm(subject)
    questions: list[dict] = []
    reading_passage = ""

    def pick_type(i: int) -> str:
        if question_format == "multiple_choice":
            return "multiple_choice"
        if question_format == "open":
            return "open"
        return "open" if i % 3 == 0 else "multiple_choice"

    if include_reading_passage:
        # Escolhe texto que ainda não foi usado pelo irmão se possível
        chosen = random.choice(OFFLINE_READING_PASSAGES)
        reading_passage = f"{chosen['title']}\n\n{chosen['passage']}"
        for q_raw in chosen["questions"]:
            if len(questions) >= count:
                break
            q_idx = len(questions) + 1
            raw_type, skill, prompt, opts_raw, corr_idx, expl = q_raw
            if raw_type == "open" or question_format == "open":
                corr_val = opts_raw[corr_idx] if raw_type == "mc" else opts_raw[0]
                acc = [corr_val] if raw_type == "mc" else opts_raw
                questions.append(
                    {
                        "id": q_idx,
                        "type": "open",
                        "prompt": prompt,
                        "options": [],
                        "correct_answer": corr_val,
                        "correct_display": corr_val,
                        "accepted_answers": acc,
                        "explanation": expl,
                        "skill_tag": skill,
                    }
                )
            else:
                corr_txt = opts_raw[corr_idx]
                dist = [o for idx_o, o in enumerate(opts_raw) if idx_o != corr_idx]
                labeled, letter = _make_mc_options(corr_txt, dist)
                questions.append(
                    {
                        "id": q_idx,
                        "type": "mc",
                        "prompt": prompt,
                        "options": labeled,
                        "correct_answer": letter,
                        "correct_display": f"{letter}) {corr_txt}",
                        "accepted_answers": [letter, corr_txt],
                        "explanation": expl,
                        "skill_tag": skill,
                    }
                )
        if len(questions) >= count:
            return questions, reading_passage

    remaining = count - len(questions)
    start_id = len(questions) + 1

    if "mat" in subj_low:
        for offset in range(remaining):
            qid = start_id + offset
            cand = None
            for _ in range(10):
                cand = _offline_math_question(qid, grade, pick_type(qid), topic)
                if _norm(cand["prompt"]) not in avoid_set:
                    avoid_set.add(_norm(cand["prompt"]))
                    break
            assert cand is not None
            questions.append(cand)
        return questions, reading_passage

    if "port" in subj_low:
        topic_low = _norm(topic)
        filtered_bank = list(PORTUGUESE_BANK)
        if topic_low:
            matched = [
                q for q in PORTUGUESE_BANK
                if _norm(q[1]) in topic_low
                or any(tok in _norm(q[1]) for tok in topic_low.split() if len(tok) >= 4)
            ]
            if matched:
                filtered_bank = matched

        # Prioriza questões diferentes das do irmão
        fresh_first = [q for q in filtered_bank if _norm(q[2]) not in avoid_set]
        rest = [q for q in filtered_bank if _norm(q[2]) in avoid_set]
        random.shuffle(fresh_first)
        random.shuffle(rest)
        ordered_bank = fresh_first + rest

        mc_pool = [q for q in ordered_bank if q[0] == "mc"]
        open_pool = [q for q in ordered_bank if q[0] == "open"]
        mc_i, op_i = 0, 0
        for offset in range(remaining):
            qid = start_id + offset
            desired = pick_type(qid)
            if (desired == "open" and open_pool) or not mc_pool:
                _, skill, prompt, accepted, _, expl = open_pool[op_i % len(open_pool)]
                op_i += 1
                questions.append(
                    {
                        "id": qid,
                        "type": "open",
                        "prompt": prompt,
                        "options": [],
                        "correct_answer": accepted[0],
                        "correct_display": accepted[0],
                        "accepted_answers": accepted,
                        "explanation": expl,
                        "skill_tag": skill,
                    }
                )
            else:
                _, skill, prompt, opts_raw, corr_idx, expl = mc_pool[mc_i % len(mc_pool)]
                mc_i += 1
                correct_text = opts_raw[corr_idx]
                distractors = [o for idx_o, o in enumerate(opts_raw) if idx_o != corr_idx]
                labeled, letter = _make_mc_options(correct_text, distractors)
                questions.append(
                    {
                        "id": qid,
                        "type": "mc",
                        "prompt": prompt,
                        "options": labeled,
                        "correct_answer": letter,
                        "correct_display": f"{letter}) {correct_text}",
                        "accepted_answers": [letter, correct_text],
                        "explanation": expl,
                        "skill_tag": skill,
                    }
                )
        return questions, reading_passage

    # Outras matérias (Ciências, História, Geografia, Inglês, Geral)
    pool = [q for q in GENERAL_BANK if _norm(q[0]) in subj_low or subj_low in _norm(q[0])] or list(GENERAL_BANK)
    random.shuffle(pool)
    for offset in range(remaining):
        qid = start_id + offset
        _, raw_type, skill, prompt, opts_raw, corr_idx, expl = pool[offset % len(pool)]
        if raw_type == "open" or question_format == "open":
            correct_val = opts_raw[corr_idx] if raw_type == "mc" else opts_raw[0]
            accepted = [correct_val] if raw_type == "mc" else opts_raw
            questions.append(
                {
                    "id": qid,
                    "type": "open",
                    "prompt": prompt,
                    "options": [],
                    "correct_answer": correct_val,
                    "correct_display": correct_val,
                    "accepted_answers": accepted,
                    "explanation": expl,
                    "skill_tag": skill,
                }
            )
        else:
            correct_text = opts_raw[corr_idx]
            distractors = [o for idx_o, o in enumerate(opts_raw) if idx_o != corr_idx]
            labeled, letter = _make_mc_options(correct_text, distractors)
            questions.append(
                {
                    "id": qid,
                    "type": "mc",
                    "prompt": prompt,
                    "options": labeled,
                    "correct_answer": letter,
                    "correct_display": f"{letter}) {correct_text}",
                    "accepted_answers": [letter, correct_text],
                    "explanation": expl,
                    "skill_tag": skill,
                }
            )
    return questions, reading_passage


# ==============================================================================
# Geração de Atividades com IA (LLM + fallback automático para Offline)
# ==============================================================================

def _sanitize_questions(raw_questions: list[dict], expected_count: int) -> list[dict]:
    cleaned = []
    letters = ["A", "B", "C", "D"]
    for idx, q in enumerate(raw_questions[:expected_count], start=1):
        prompt = str(q.get("prompt") or q.get("question") or "").strip()
        if not prompt:
            continue
        qtype = "open" if str(q.get("type", "")).lower() in ("open", "aberta", "dissertativa") else "mc"
        options = [str(o).strip() for o in (q.get("options") or []) if str(o).strip()]
        if qtype == "mc" and len(options) < 2:
            qtype = "open"

        if qtype == "mc":
            formatted_opts = []
            for i, opt in enumerate(options[:4]):
                clean_opt = re.sub(r"^[A-Da-d][\)\.\-:\s]+", "", opt).strip()
                formatted_opts.append(f"{letters[i]}) {clean_opt}")
            corr = str(q.get("correct_answer") or "A").strip().upper()
            if len(corr) > 1 and corr[0] in letters and corr[1] in (")", ".", " ", "-"):
                corr = corr[0]
            if corr not in letters[: len(formatted_opts)]:
                corr = "A"
            corr_idx = letters.index(corr)
            correct_display = formatted_opts[corr_idx]
            accepted = [corr, re.sub(r"^[A-D]\)\s*", "", correct_display)]
        else:
            formatted_opts = []
            corr = str(q.get("correct_answer") or "").strip()
            correct_display = corr
            raw_acc = q.get("accepted_answers") or []
            accepted = [str(a).strip() for a in raw_acc if str(a).strip()]
            if corr and corr not in accepted:
                accepted.insert(0, corr)

        cleaned.append(
            {
                "id": idx,
                "type": qtype,
                "prompt": prompt,
                "options": formatted_opts,
                "correct_answer": corr,
                "correct_display": correct_display,
                "accepted_answers": accepted,
                "explanation": str(q.get("explanation") or "Revise o enunciado com atenção.").strip(),
                "skill_tag": str(q.get("skill_tag") or "Geral").strip(),
            }
        )
    return cleaned


def generate_quiz_with_ai(
    settings: dict,
    subject: str,
    grade_level: str,
    topic: str,
    question_count: int,
    question_format: str,
    difficulty: str = "medium",
    include_reading_passage: bool = False,
    avoid_prompts: list[str] | None = None,
    image_bytes: bytes | None = None,
    image_mime: str = "image/jpeg",
) -> tuple[list[dict], str, str]:
    diff_label = {"easy": "FÁCIL (introdução/fixação leve)", "medium": "MÉDIO (padrão da série)", "hard": "DIFÍCIL (desafio/revisão de prova)"}.get(difficulty, "MÉDIO")

    format_instruction = {
        "multiple_choice": f"Todas as {question_count} questões devem ser de múltipla escolha (type: 'mc') com 4 alternativas (A, B, C, D).",
        "open": f"Todas as {question_count} questões devem ser abertas de resposta curta (type: 'open', options: []).",
        "mixed": (
            f"Faça um formato MISTO: cerca de {max(1, int(round(question_count * 0.7)))} questões de múltipla escolha (type: 'mc', 4 alternativas) "
            f"e {max(1, question_count - int(round(question_count * 0.7)))} questões abertas de resposta curta (type: 'open', options: [])."
        ),
    }.get(question_format, "Formato misto de múltipla escolha e abertas curtas.")

    if image_bytes:
        topic_line = (
            f"ANALISE A FOTO DA PÁGINA DO LIVRO/CADERNO ANEXADA e crie TODAS as {question_count} questões "
            f"baseadas no conteúdo mostrado na imagem"
            + (f" (com foco em '{topic.strip()}')." if topic.strip() else ".")
        )
    elif topic.strip():
        topic_line = (
            f"REGRA ESTRITA DE ASSUNTO: TODAS as {question_count} questões devem tratar EXCLUSIVAMENTE de '{topic.strip()}'. "
            f"NÃO inclua outros temas ou outras operações fora de '{topic.strip()}'."
        )
    else:
        topic_line = "Como nenhum assunto específico foi exigido, cubra tópicos variados apropriados à série (padrão BNCC Brasil)."

    passage_rule = (
        "INCLUA um campo 'reading_passage' com um textinho curto e envolvente (1 a 2 parágrafos) adequado a uma criança de 9 anos, "
        "e faça perguntas de interpretação baseadas nesse texto!"
        if include_reading_passage
        else "Deixe 'reading_passage' como string vazia ''."
    )

    avoid_block = ""
    if avoid_prompts:
        avoid_block = "\nIMPORTANTE (evitar cola entre irmãos): NÃO repita nenhuma destas questões:\n" + "\n".join(f"- {p}" for p in avoid_prompts[:20])

    prompt = f"""Crie exatamente {question_count} questões escolares em Português do Brasil para um estudante do {grade_level} na matéria {subject}.
Nível de dificuldade: {diff_label}.
{topic_line}
{passage_rule}
{format_instruction}{avoid_block}

Regras obrigatórias:
- Todas as questões devem ter gabarito 100% correto, sem pegadinhas ambíguas.
- Em questões 'mc', 'options' deve ter 4 strings (sem repetir letra) e 'correct_answer' deve ser apenas 'A', 'B', 'C' ou 'D'.
- Em questões 'open', a resposta deve ser objetiva e curta, com 'accepted_answers' listando variações aceitas.
- LINGUAGEM PARA CRIANÇA DE 9 ANOS: toda 'explanation' deve ser explicada de jeito simples, carinhoso e fácil de uma criança de 9 anos entender!
- Inclua 'skill_tag' curta indicando a habilidade.

Responda APENAS com JSON neste formato exato:
{{
  "reading_passage": "",
  "questions": [
    {{
      "type": "mc",
      "prompt": "Enunciado da questão",
      "options": ["Opção 1", "Opção 2", "Opção 3", "Opção 4"],
      "correct_answer": "A",
      "accepted_answers": ["A", "Opção 1"],
      "explanation": "Explicação simples e amigável para uma criança de 9 anos.",
      "skill_tag": "Habilidade"
    }}
  ]
}}"""

    raw_text, used_provider = _invoke_llm(settings, prompt, image_bytes=image_bytes, image_mime=image_mime)
    if raw_text:
        try:
            parsed = _extract_json(raw_text)
            q_list = parsed.get("questions") if isinstance(parsed, dict) else parsed
            passage = str(parsed.get("reading_passage") or "").strip() if isinstance(parsed, dict) else ""
            if isinstance(q_list, list):
                cleaned = _sanitize_questions(q_list, question_count)
                if len(cleaned) >= max(3, int(question_count * 0.7)):
                    if len(cleaned) < question_count:
                        extra, _ = _generate_offline_quiz(
                            subject, grade_level, topic, question_count - len(cleaned),
                            question_format, difficulty=difficulty, include_reading_passage=False
                        )
                        for offset, eq in enumerate(extra, start=len(cleaned) + 1):
                            eq["id"] = offset
                            cleaned.append(eq)
                    return cleaned, passage, used_provider
        except Exception:
            pass

    qs, passage = _generate_offline_quiz(
        subject, grade_level, topic, question_count, question_format,
        difficulty=difficulty, include_reading_passage=include_reading_passage, avoid_prompts=avoid_prompts
    )
    return qs, passage, "offline"


def regenerate_single_question(
    settings: dict,
    subject: str,
    grade_level: str,
    topic: str,
    question_id: int,
    question_type: str,
    existing_prompts: list[str],
) -> tuple[dict, str]:
    q_fmt = "multiple_choice" if question_type == "mc" else "open"
    topic_rule = (
        f"A questão deve tratar EXCLUSIVAMENTE do assunto '{topic.strip()}'."
        if topic.strip()
        else "Escolha um tópico apropriado à série."
    )
    avoid_text = "\n".join(f"- {p}" for p in existing_prompts[:15])
    prompt = f"""Crie EXATAMENTE 1 nova questão escolar em Português do Brasil para {grade_level} em {subject}.
{topic_rule}
Tipo obrigatório: {'múltipla escolha (type: "mc", 4 opções)' if q_fmt == 'multiple_choice' else 'aberta curta (type: "open", options: [])'}.
NÃO repita nenhuma destas questões já existentes:
{avoid_text}

Responda APENAS com JSON:
{{
  "questions": [
    {{
      "type": "{question_type}",
      "prompt": "Enunciado",
      "options": ["Opção 1", "Opção 2", "Opção 3", "Opção 4"],
      "correct_answer": "A",
      "accepted_answers": ["A"],
      "explanation": "Explicação curta",
      "skill_tag": "Habilidade"
    }}
  ]
}}"""

    raw_text, used_provider = _invoke_llm(settings, prompt)
    if raw_text:
        try:
            parsed = _extract_json(raw_text)
            q_list = parsed.get("questions") if isinstance(parsed, dict) else parsed
            if isinstance(q_list, list) and q_list:
                cleaned = _sanitize_questions(q_list, 1)
                if cleaned:
                    cleaned[0]["id"] = question_id
                    return cleaned[0], used_provider
        except Exception:
            pass

    # Fallback offline tentando evitar duplicata
    existing_norm = {_norm(p) for p in existing_prompts}
    candidate = None
    for attempt in range(1, 12):
        batch, _ = _generate_offline_quiz(subject, grade_level, topic, 1, q_fmt)
        candidate = batch[0]
        if _norm(candidate["prompt"]) not in existing_norm:
            break
    assert candidate is not None
    candidate["id"] = question_id
    return candidate, "offline"


# ==============================================================================
# Correção Inteligente com Taxa de Acerto + Relatório Pedagógico para os Pais
# ==============================================================================

def _offline_match_open(child_answer: str, accepted: list[str], correct_answer: str) -> bool:
    ans = _norm(child_answer)
    if not ans:
        return False
    candidates = [_norm(a) for a in (accepted or []) if _norm(a)]
    c_norm = _norm(correct_answer)
    if c_norm and c_norm not in candidates:
        candidates.append(c_norm)

    for cand in candidates:
        if ans == cand:
            return True
        # Comparação numérica tolerante (ex: "12" == "12,0" == "r$ 12")
        ans_nums = re.findall(r"-?\d+(?:[.,]\d+)?", ans)
        cand_nums = re.findall(r"-?\d+(?:[.,]\d+)?", cand)
        if len(cand_nums) == 1 and len(ans_nums) == 1:
            try:
                if abs(float(ans_nums[0].replace(",", ".")) - float(cand_nums[0].replace(",", "."))) < 1e-6:
                    return True
            except ValueError:
                pass
        if len(cand) >= 4 and cand in ans:
            return True
    return False


def grade_quiz_with_ai(
    settings: dict,
    subject: str,
    grade_level: str,
    questions: list[dict],
    answers_map: dict[str, str],
) -> dict:
    results_by_id: dict[int, dict] = {}
    open_items_for_llm: list[dict] = []

    for q in questions:
        qid = int(q["id"])
        raw_ans = str(answers_map.get(str(qid), "") or "").strip()
        if q.get("type") == "mc":
            norm_ans = raw_ans.upper()[:1] if raw_ans else ""
            expected = str(q.get("correct_answer", "A")).strip().upper()[:1]
            is_ok = norm_ans == expected
            results_by_id[qid] = {
                "question_id": qid,
                "type": "mc",
                "prompt": q["prompt"],
                "skill_tag": q.get("skill_tag", "Geral"),
                "child_answer": raw_ans or "(sem resposta)",
                "correct_answer": q.get("correct_display") or expected,
                "is_correct": is_ok,
                "feedback": "Parabéns! Resposta correta." if is_ok else q.get("explanation", "Resposta incorreta."),
            }
        else:
            open_items_for_llm.append(
                {
                    "id": qid,
                    "prompt": q["prompt"],
                    "expected": q.get("correct_answer", ""),
                    "accepted": q.get("accepted_answers", []),
                    "child_answer": raw_ans,
                    "explanation": q.get("explanation", ""),
                    "skill_tag": q.get("skill_tag", "Geral"),
                }
            )

    grader_used = "offline"
    ai_summary = ""

    # Se existem questões abertas ou queremos parecer pedagógico via IA externa
    if open_items_for_llm and settings.get("provider", "auto") != "offline":
        grade_prompt = f"""Corrija as questões abertas abaixo de uma CRIANÇA DE 9 ANOS ({grade_level}) em {subject}.
Seja justo, carinhoso e pedagógico: aceite respostas equivalentes corretas (erros pequenos de maiúscula ou número equivalente).
Explique cada acerto ou erro com palavras bem simples que uma criança de 9 anos consiga entender facilmente!

Questões:
{json.dumps(open_items_for_llm, ensure_ascii=False)}

Responda APENAS com JSON no formato:
{{
  "graded": [
    {{"id": 1, "is_correct": true, "feedback": "Muito bem! ... (explicação simples para 9 anos)"}}
  ],
  "summary": "Resumo de 2 frases para os pais destacando acertos e o que reforçar."
}}"""
        raw_resp, used = _invoke_llm(settings, grade_prompt)
        if raw_resp:
            try:
                parsed = _extract_json(raw_resp)
                graded_map = {int(g["id"]): g for g in parsed.get("graded", [])}
                grader_used = used
                ai_summary = str(parsed.get("summary") or "").strip()
                for item in open_items_for_llm:
                    g = graded_map.get(item["id"])
                    if g is not None:
                        is_ok = bool(g.get("is_correct"))
                        fb = str(g.get("feedback") or item["explanation"]).strip()
                    else:
                        is_ok = _offline_match_open(item["child_answer"], item["accepted"], item["expected"])
                        fb = "Resposta correta!" if is_ok else item["explanation"]
                    results_by_id[item["id"]] = {
                        "question_id": item["id"],
                        "type": "open",
                        "prompt": item["prompt"],
                        "skill_tag": item["skill_tag"],
                        "child_answer": item["child_answer"] or "(sem resposta)",
                        "correct_answer": item["expected"],
                        "is_correct": is_ok,
                        "feedback": fb,
                    }
                open_items_for_llm = []
            except Exception:
                pass

    # Fallback determinístico/inteligente para questões abertas restantes
    for item in open_items_for_llm:
        is_ok = _offline_match_open(item["child_answer"], item["accepted"], item["expected"])
        results_by_id[item["id"]] = {
            "question_id": item["id"],
            "type": "open",
            "prompt": item["prompt"],
            "skill_tag": item["skill_tag"],
            "child_answer": item["child_answer"] or "(sem resposta)",
            "correct_answer": item["expected"],
            "is_correct": is_ok,
            "feedback": "Parabéns! Resposta correta." if is_ok else f"Esperado: {item['expected']}. {item['explanation']}",
        }

    ordered = [results_by_id[int(q["id"])] for q in questions]
    total = len(ordered)
    correct = sum(1 for r in ordered if r["is_correct"])
    accuracy = round((correct / total) * 100.0, 1) if total > 0 else 0.0

    if not ai_summary:
        weak_skills = []
        strong_skills = []
        for r in ordered:
            tag = r.get("skill_tag") or "Geral"
            if r["is_correct"]:
                if tag not in strong_skills:
                    strong_skills.append(tag)
            else:
                if tag not in weak_skills:
                    weak_skills.append(tag)
        parts = [f"Acertou {correct} de {total} questões ({accuracy:.0f}%) em {subject}."]
        if strong_skills:
            parts.append("Mandou bem em: " + ", ".join(strong_skills[:3]) + ".")
        if weak_skills:
            parts.append("Vale reforçar: " + ", ".join(weak_skills[:3]) + ".")
        else:
            parts.append("Desempenho excelente, gabaritou tudo!")
        ai_summary = " ".join(parts)

    return {
        "graded_items": ordered,
        "correct_count": correct,
        "total_count": total,
        "accuracy_pct": accuracy,
        "ai_summary": ai_summary,
        "ai_grader_used": grader_used,
    }


# ==============================================================================
# Tarefas Domésticas: Sugestões da IA + Interpretação de Tarefa por Voz
# ==============================================================================

DOMESTIC_TASK_SUGGESTIONS = [
    {
        "title": "Lavar e secar a louça",
        "description": "Lavar pratos, copos e talheres e deixar a pia limpa.",
        "reward_minutes": 30,
        "assignment_mode": "house",
        "proof_type": "photo",
        "require_before_approval": True,
        "repeat_rule": "daily",
    },
    {
        "title": "Arrumar a cama e organizar o quarto",
        "description": "Esticar o lençol, guardar roupas e organizar o chão.",
        "reward_minutes": 20,
        "assignment_mode": "single",
        "proof_type": "photo",
        "require_before_approval": True,
        "repeat_rule": "daily",
    },
    {
        "title": "Varrer e passar pano na sala",
        "description": "Varrer bem os cantos e tirar a poeira do chão.",
        "reward_minutes": 25,
        "assignment_mode": "house",
        "proof_type": "video",
        "require_before_approval": True,
        "repeat_rule": "weekdays",
    },
    {
        "title": "Recolher o lixo dos cômodos",
        "description": "Juntar os lixinhos da casa e colocar no saco grande.",
        "reward_minutes": 15,
        "assignment_mode": "house",
        "proof_type": "photo",
        "require_before_approval": False,
        "repeat_rule": "daily",
    },
    {
        "title": "Limpar o quintal / garagem juntos",
        "description": "Varrer folhas, recolher brinquedos e lavar o piso.",
        "reward_minutes": 40,
        "assignment_mode": "duo",
        "proof_type": "video",
        "require_before_approval": True,
        "repeat_rule": "once",
    },
    {
        "title": "Recolher e dobrar roupas do varal",
        "description": "Tirar roupas secas do varal e levar dobradas para o quarto.",
        "reward_minutes": 20,
        "assignment_mode": "house",
        "proof_type": "photo",
        "require_before_approval": True,
        "repeat_rule": "weekdays",
    },
    {
        "title": "Organizar a mesa após a refeição",
        "description": "Tirar pratos, limpar a mesa com pano úmido e guardar cadeiras.",
        "reward_minutes": 15,
        "assignment_mode": "house",
        "proof_type": "photo",
        "require_before_approval": False,
        "repeat_rule": "daily",
    },
    {
        "title": "Dar comida e trocar água do pet",
        "description": "Lavar o potinho de água e colocar ração na medida certa.",
        "reward_minutes": 10,
        "assignment_mode": "house",
        "proof_type": "photo",
        "require_before_approval": False,
        "repeat_rule": "daily",
    },
    {
        "title": "Guardar sapatos e mochilas no lugar",
        "description": "Deixar a entrada e a sala sem calçados espalhados.",
        "reward_minutes": 15,
        "assignment_mode": "duo",
        "proof_type": "photo",
        "require_before_approval": True,
        "repeat_rule": "daily",
    },
]


def suggest_domestic_tasks_with_ai(settings: dict, context_hint: str = "", count: int = 5) -> tuple[list[dict], str]:
    hint_line = f"Contexto da família: {context_hint.strip()}." if context_hint.strip() else "Família com 2 filhos em casa."
    prompt = f"""Sugira {count} tarefas DOMÉSTICAS práticas para crianças/adolescentes ajudarem em casa (NÃO inclua tarefas de estudo, leitura ou lição de casa — apenas afazeres domésticos, limpeza, lavagem, organização e manutenção).
{hint_line}

Para cada tarefa, sugira:
- title: nome curto e claro
- description: o que precisa fazer
- reward_minutes: tempo sugerido em minutos (10 a 60)
- assignment_mode: "single" (individual), "house" (tarefa da casa para eles decidirem quem pega) ou "duo" (os dois fazem juntos)
- proof_type: "photo", "video" ou "none"
- require_before_approval: true (quando vale ver o Antes para avaliar se há bagunça/louça) ou false
- repeat_rule: "once", "daily" ou "weekdays"

Responda APENAS com JSON:
{{"suggestions": [{{ ... }}]}}"""

    raw_text, used = _invoke_llm(settings, prompt)
    if raw_text:
        try:
            parsed = _extract_json(raw_text)
            items = parsed.get("suggestions") if isinstance(parsed, dict) else parsed
            if isinstance(items, list) and items:
                clean = []
                for it in items[:count]:
                    title = str(it.get("title") or "").strip()
                    if not title:
                        continue
                    mode = str(it.get("assignment_mode") or "house").lower()
                    if mode not in ("single", "house", "duo"):
                        mode = "house"
                    ptype = str(it.get("proof_type") or "photo").lower()
                    if ptype not in ("none", "photo", "video"):
                        ptype = "photo"
                    rrule = str(it.get("repeat_rule") or "daily").lower()
                    if rrule not in ("once", "daily", "weekdays", "custom"):
                        rrule = "daily"
                    mins = max(5, min(180, int(it.get("reward_minutes") or 20)))
                    clean.append(
                        {
                            "title": title,
                            "description": str(it.get("description") or "").strip(),
                            "reward_minutes": mins,
                            "assignment_mode": mode,
                            "proof_type": ptype,
                            "require_before_approval": bool(it.get("require_before_approval", True)),
                            "repeat_rule": rrule,
                        }
                    )
                if clean:
                    return clean, used
        except Exception:
            pass

    pool = list(DOMESTIC_TASK_SUGGESTIONS)
    random.shuffle(pool)
    return pool[:count], "offline"


def parse_voice_task_text(settings: dict, transcript: str, child_names: list[str] | None = None) -> dict:
    """Converte uma frase falada pelo pai em campos estruturados de Tarefa Doméstica."""
    raw = (transcript or "").strip()
    names = child_names or []
    if settings.get("provider", "auto") != "offline" and raw:
        prompt = f"""Transforme esta frase falada por um pai em uma tarefa doméstica estruturada.
Frase: "{raw}"
Filhos cadastrados: {names}

Responda APENAS com JSON:
{{
  "title": "Título curto limpo",
  "description": "Detalhes opcionais",
  "reward_minutes": 20,
  "assignment_mode": "single | house | duo",
  "target_child_name": "nome do filho se mencionado, senão vazio",
  "proof_type": "photo | video | none",
  "require_before_approval": true,
  "repeat_rule": "once | daily | weekdays"
}}"""
        resp_txt, _ = _invoke_llm(settings, prompt)
        if resp_txt:
            try:
                d = _extract_json(resp_txt)
                if isinstance(d, dict) and d.get("title"):
                    return {
                        "title": str(d.get("title")).strip(),
                        "description": str(d.get("description") or "").strip(),
                        "reward_minutes": max(1, min(600, int(d.get("reward_minutes") or 20))),
                        "assignment_mode": d.get("assignment_mode") if d.get("assignment_mode") in ("single", "house", "duo") else "house",
                        "target_child_name": str(d.get("target_child_name") or "").strip(),
                        "proof_type": d.get("proof_type") if d.get("proof_type") in ("none", "photo", "video") else "photo",
                        "require_before_approval": bool(d.get("require_before_approval", False)),
                        "repeat_rule": d.get("repeat_rule") if d.get("repeat_rule") in ("once", "daily", "weekdays", "custom") else "daily",
                    }
            except Exception:
                pass

    # Parser determinístico offline rápido e confiável
    low = _norm(raw)
    mins = 20
    m_min = re.search(r"(\d+)\s*(?:min|minuto|minutos|m\b)", low)
    m_hr = re.search(r"(\d+)\s*(?:h\b|hora|horas)", low)
    if m_hr:
        mins = int(m_hr.group(1)) * 60
    elif m_min:
        mins = int(m_min.group(1))

    proof_type = "photo"
    if "video" in low:
        proof_type = "video"
    elif "sem foto" in low or "sem prova" in low or "sem midia" in low:
        proof_type = "none"

    require_before = "antes e depois" in low or "antes" in low

    assignment_mode = "house"
    target_child_name = ""
    if any(k in low for k in ("dupla", "os dois", "juntos", "ambos")):
        assignment_mode = "duo"
    else:
        for nm in names:
            if _norm(nm) and _norm(nm) in low:
                assignment_mode = "single"
                target_child_name = nm
                break

    repeat_rule = "daily"
    if any(k in low for k in ("so hoje", "uma vez", "unica", "avulsa")):
        repeat_rule = "once"
    elif any(k in low for k in ("segunda a sexta", "semana", "dias uteis")):
        repeat_rule = "weekdays"

    # Limpa o título removendo trechos de comando de minutos/prova
    clean_title = re.sub(
        r"(?i)\b(\d+\s*(minutos?|mins?|horas?|h)\b|foto\s+antes\s+e\s+depois|video\s+antes\s+e\s+depois|antes\s+e\s+depois|com\s+foto|com\s+video|sem\s+foto|sem\s+prova|tarefa\s+da\s+casa|em\s+dupla|os\s+dois\s+juntos|todo\s+dia|diaria|so\s+hoje|uma\s+vez)\b",
        "",
        raw,
    )
    clean_title = re.sub(r"[,;\-–]+\s*$", "", clean_title)
    clean_title = re.sub(r"\s{2,}", " ", clean_title).strip(" ,.-")
    if not clean_title:
        clean_title = raw[:80] or "Nova tarefa doméstica"
    clean_title = clean_title[0].upper() + clean_title[1:]

    return {
        "title": clean_title,
        "description": "",
        "reward_minutes": max(1, min(600, mins)),
        "assignment_mode": assignment_mode,
        "target_child_name": target_child_name,
        "proof_type": proof_type,
        "require_before_approval": require_before,
        "repeat_rule": repeat_rule,
    }


# ==============================================================================
# Treinamento (Foco Futebol): Sugestões da IA em formato de VÍDEO real
# ==============================================================================

DEFAULT_FOOTBALL_IDEAS = [
    {
        "title": "Domínio de bola e passe na parede",
        "search_query": "treino dominio de bola e passe na parede futebol em casa",
        "goal_text": "3 séries de 2 minutos alternando perna direita e esquerda",
        "reward_minutes": 30,
        "assignment_mode": "single",
    },
    {
        "title": "Condução de bola e drible entre cones",
        "search_query": "treino conducao de bola e drible cones futebol em casa",
        "goal_text": "3 séries de 10 idas e voltas com garrafas/cones",
        "reward_minutes": 30,
        "assignment_mode": "single",
    },
    {
        "title": "Controle de bola e embaixadinhas",
        "search_query": "treino controle de bola embaixadinha iniciante futebol",
        "goal_text": "10 minutos praticando domínio no ar e embaixadinhas",
        "reward_minutes": 25,
        "assignment_mode": "single",
    },
    {
        "title": "Troca de passes e domínio em dupla",
        "search_query": "treino passe e dominio futebol em dupla",
        "goal_text": "50 passes certos com cada perna entre os dois irmãos",
        "reward_minutes": 35,
        "assignment_mode": "duo",
    },
    {
        "title": "Agilidade, coordenação e velocidade com bola",
        "search_query": "treino agilidade e coordenacao futebol em casa espaco pequeno",
        "goal_text": "3 séries de 90 segundos com 30s de descanso",
        "reward_minutes": 30,
        "assignment_mode": "single",
    },
]


def suggest_football_trainings_with_ai(settings: dict, focus_hint: str = "", count: int = 4) -> tuple[list[dict], str]:
    """Gera sugestões de treino de futebol + busca vídeos REAIS no YouTube para cada sugestão."""
    from training_media import search_youtube_training_videos

    hint = (focus_hint or "").strip()
    ideas = []
    used = "offline"

    if settings.get("provider", "auto") != "offline":
        prompt = f"""Sugira {count} treinos práticos de FUTEBOL para crianças/adolescentes fazerem em casa ou quintal.
Foco pedido pelo pai: "{hint or 'fundamentos gerais de futebol (domínio, passe, drible, condução, agilidade)'}".

Para cada treino, forneça:
- title: nome curto do treino
- search_query: frase curta em português para buscar um vídeo demonstrativo real no YouTube
- goal_text: meta clara (séries, repetições ou tempo)
- reward_minutes: tempo sugerido em minutos (15 a 60)
- assignment_mode: "single" (individual) ou "duo" (os dois irmãos treinando juntos)

Responda APENAS com JSON:
{{"trainings": [{{ ... }}]}}"""
        raw, prov = _invoke_llm(settings, prompt)
        if raw:
            try:
                parsed = _extract_json(raw)
                arr = parsed.get("trainings") if isinstance(parsed, dict) else parsed
                if isinstance(arr, list) and arr:
                    used = prov
                    for it in arr[:count]:
                        ideas.append(
                            {
                                "title": str(it.get("title") or "Treino de Futebol").strip(),
                                "search_query": str(it.get("search_query") or f"treino futebol {it.get('title', '')}").strip(),
                                "goal_text": str(it.get("goal_text") or "3 séries de 2 minutos").strip(),
                                "reward_minutes": max(10, min(120, int(it.get("reward_minutes") or 30))),
                                "assignment_mode": "duo" if it.get("assignment_mode") == "duo" else "single",
                            }
                        )
            except Exception:
                ideas = []

    if not ideas:
        if hint:
            ideas = [
                {
                    "title": f"Treino de futebol: {hint}",
                    "search_query": f"treino de futebol {hint} em casa",
                    "goal_text": "3 séries de 2 minutos executando o movimento completo",
                    "reward_minutes": 30,
                    "assignment_mode": "duo" if any(k in _norm(hint) for k in ("dupla", "dois", "junto", "passe")) else "single",
                },
                {
                    "title": f"Exercício prático de {hint}",
                    "search_query": f"exercicio futebol {hint} passo a passo",
                    "goal_text": "20 repetições com cada perna",
                    "reward_minutes": 30,
                    "assignment_mode": "single",
                },
            ] + DEFAULT_FOOTBALL_IDEAS[: max(0, count - 2)]
        else:
            ideas = list(DEFAULT_FOOTBALL_IDEAS[:count])

    # Para cada sugestão, busca vídeo real no YouTube (para já entregar em formato de VÍDEO!)
    enriched = []
    for idea in ideas[:count]:
        videos = []
        try:
            videos = search_youtube_training_videos(idea["search_query"], limit=2)
        except Exception:
            videos = []
        enriched.append(
            {
                "title": idea["title"],
                "goal_text": idea["goal_text"],
                "reward_minutes": idea["reward_minutes"],
                "assignment_mode": idea["assignment_mode"],
                "search_query": idea["search_query"],
                "videos": videos,
            }
        )
    return enriched, used


# ==============================================================================
# Estudos: Escrita à Mão no Caderno (Tema + Texto pronto + Linhas) e Livros Físicos
# ==============================================================================

OFFLINE_WRITING_TEMPLATES = [
    {
        "theme": "O Gol Decisivo no Último Minuto",
        "text": (
            "Era a final do campeonato da escola e o placar estava empatado em dois a dois. "
            "Faltava apenas um minuto para o juiz apitar o fim do jogo e a torcida gritava sem parar. "
            "Recebi a bola perto do meio de campo, respirei fundo e conduzi com calma driblando o primeiro zagueiro. "
            "Quando cheguei perto da área, olhei para o goleiro e chutei forte no cantinho esquerdo. "
            "A bola balançou a rede e todos os meus amigos correram para me abraçar comemorando a vitória. "
            "Naquele dia aprendi que treinar com dedicação e jogar em equipe faz toda a diferença."
        ),
    },
    {
        "theme": "O Dia em que Meu Cachorro Começou a Falar",
        "text": (
            "Numa manhã de domingo, acordei com um barulho diferente vindo da cozinha da minha casa. "
            "Quando cheguei lá, levei o maior susto da minha vida: o meu cachorro estava sentado e deu bom dia! "
            "Ele me contou que adorava passear na praça, mas que não gostava nada da hora do banho com água fria. "
            "Passamos a tarde inteira conversando sobre brincadeiras, petiscos favoritos e aventuras no quintal. "
            "Antes de dormir, ele piscou para mim e disse que esse seria o nosso segredo especial para sempre."
        ),
    },
    {
        "theme": "Uma Viagem Misteriosa ao Planeta Azul",
        "text": (
            "Dentro da minha mochila escolar apareceu um bilhete brilhante convidando para uma viagem espacial. "
            "Em poucos segundos, um foguete silencioso pousou no quintal e abriu a porta com luzes coloridas. "
            "Voamos acima das nuvens, passamos perto da Lua e chegamos a um planeta onde as árvores brilhavam no escuro. "
            "Os moradores de lá eram muito educados e adoravam jogar bola usando uma bola que flutuava devagar. "
            "Voltei antes do jantar com a cabeça cheia de histórias incríveis para contar para a minha família."
        ),
    },
]


def suggest_writing_task_with_ai(
    settings: dict,
    theme_hint: str = "",
    min_lines: int = 10,
    mode: str = "copy",
) -> tuple[dict, str]:
    """
    Sugere um tema divertido para criança de 9 anos E entrega um texto pronto
    compatível com o número de linhas desejado (tanto para cópia/caligrafia quanto redação).
    """
    approx_words = max(40, min_lines * 10)
    hint = (theme_hint or "").strip()
    if settings.get("provider", "auto") != "offline":
        mode_desc = (
            f"entregue um texto bem escrito de aproximadamente {approx_words} palavras (~{min_lines} linhas de caderno) para a criança copiar à mão treinando caligrafia e ortografia."
            if mode == "copy"
            else f"sugira um tema divertido e entregue um texto-modelo/começo de história (~{approx_words} palavras) para inspirar uma redação de {min_lines} linhas no caderno."
        )
        prompt = f"""Crie uma atividade de ESCRITA À MÃO NO CADERNO para uma criança de 9 anos em Português do Brasil.
Tema pedido pelo pai: "{hint or 'escolha um tema divertido (futebol, aventura, animais ou amizade)'}".
Objetivo: {mode_desc}
Sugira também quantos minutos de celular vale essa atividade (entre 15 e 45 minutos, proporcional às {min_lines} linhas).

Responda APENAS com JSON:
{{
  "theme": "Título curto do tema",
  "reference_text": "Texto completo pronto em português correto e linguagem para 9 anos.",
  "reward_minutes": 25
}}"""
        raw, prov = _invoke_llm(settings, prompt)
        if raw:
            try:
                d = _extract_json(raw)
                if isinstance(d, dict) and d.get("theme") and d.get("reference_text"):
                    return {
                        "theme": str(d["theme"]).strip(),
                        "reference_text": str(d["reference_text"]).strip(),
                        "min_lines": min_lines,
                        "mode": mode,
                        "reward_minutes": max(10, min(120, int(d.get("reward_minutes") or max(15, min_lines * 2)))),
                    }, prov
            except Exception:
                pass

    tpl = random.choice(OFFLINE_WRITING_TEMPLATES)
    theme = hint.capitalize() if hint else tpl["theme"]
    text = tpl["text"]
    if hint:
        text = (
            f"Hoje vamos falar sobre {hint.lower()}. "
            "Quando prestamos atenção em cada detalhe, descobrimos coisas muito interessantes no nosso dia a dia. "
            f"Escrever com calma sobre {hint.lower()} ajuda a organizar as ideias, melhorar a letra no caderno e aprender palavras novas. "
            "Procure caprichar nos parágrafos, na pontuação e nos acentos até completar todas as linhas combinadas. "
            "No final, releia tudo em voz alta para conferir se a história ficou clara e bem bonita!"
        )
    return {
        "theme": theme,
        "reference_text": text,
        "min_lines": min_lines,
        "mode": mode,
        "reward_minutes": max(15, min(60, min_lines * 2)),
    }, "offline"


def generate_book_questions_with_ai(settings: dict, book_title: str, media_type: str = "book") -> tuple[list[str], str]:
    """Gera 3 perguntas rápidas sobre um livro físico ou filme para ajudar o pai a confirmar o aprendizado."""
    title = (book_title or "").strip()
    is_movie = media_type == "movie"
    kind_noun = "filme" if is_movie else "livro"
    action_verb = "assistiu ao filme" if is_movie else "leu o livro"
    if settings.get("provider", "auto") != "offline" and title:
        prompt = f"""Crie EXATAMENTE 3 perguntas simples, diretas e amigáveis para uma criança de 9 anos responder sobre o {kind_noun} "{title}".
Se você conhecer esse {kind_noun}, faça 3 perguntas específicas sobre personagens e acontecimentos reais do {kind_noun}.
Se não tiver certeza absoluta sobre os detalhes, faça 3 perguntas inteligentes que qualquer pessoa que {action_verb} consegue responder (sem inventar fatos falsos!).

Responda APENAS com JSON:
{{
  "questions": ["Pergunta 1?", "Pergunta 2?", "Pergunta 3?"]
}}"""
        raw, prov = _invoke_llm(settings, prompt)
        if raw:
            try:
                d = _extract_json(raw)
                qs = d.get("questions") if isinstance(d, dict) else d
                if isinstance(qs, list):
                    clean = [str(q).strip() for q in qs if str(q).strip()][:3]
                    if len(clean) == 3:
                        return clean, prov
            except Exception:
                pass

    if is_movie:
        return [
            f"Quem é o personagem principal do filme '{title}' e o que ele queria fazer?",
            "Qual foi o momento mais emocionante ou difícil do filme?",
            "Como o filme terminou e qual lição ou parte você mais gostou?",
        ], "offline"

    return [
        f"Quem é o personagem principal do livro '{title}' e como ele é?",
        "Qual foi o maior problema ou aventura que aconteceu no meio da história?",
        "Como a história terminou e qual parte você mais gostou?",
    ], "offline"
