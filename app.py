"""Pakistan Food Composition RAG: FAISS + fastembed + Groq + Flask."""
import os, re, threading
import faiss
import numpy as np
import pypdfium2 as pdfium
from flask import Flask, jsonify, request
from groq import Groq

PDF_PATH = os.getenv("PDF_PATH", "food_table.pdf")
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
MAX_CONTEXT = 9000  # characters; keeps requests within Groq's free tokens/minute

HEAD_A = ("Columns: Sr | English | Urdu | Scientific | Energy kcal | Moisture g | Protein g | "
          "Fat g | Carbohydrate g | Fibre g | Ash g (per 100 g)")
HEAD_B = ("Columns: Sr | Calcium mg | Phosphorus mg | Iron mg | Zinc mg | Iodine ppm | Thiamin mg | "
          "Riboflavin mg | Niacin mg | Vit C mg | Beta-carotene mcg | Vit A RE | Cholesterol mg (per 100 g)")

status = {"ready": False, "message": "Reading the PDF and building embeddings..."}
pages, groups, chunks, owners = {}, [], [], []
index = embedder = None

def load_pdf():
    pdf = pdfium.PdfDocument(PDF_PATH)
    for n in range(1, 68):  # page 68 onwards is the bibliography
        page = pdf[n - 1]
        text = page.get_textpage()
        pages[n] = text.get_text_range().replace("\r", "")
        text.close()
        page.close()
    pdf.close()
    if sum(map(len, pages.values())) < 5000:
        raise RuntimeError("PDF has no text layer. Use the supplied food_table.pdf, not the raw scan.")
    n = 1
    while n <= 67:
        # PDF pages 13-46 are table spreads: foods on the left, minerals/vitamins on the next page
        if 13 <= n <= 45 and n % 2 == 1:
            groups.append((n, n + 1)); n += 2
        else:
            groups.append((n,)); n += 1

def build_index():
    global index, embedder
    try:
        from fastembed import TextEmbedding
        load_pdf()
        for g, group in enumerate(groups):
            # Only embed the first page of a spread: the second is mostly bare numbers
            lines = [l for l in pages[group[0]].splitlines() if len(re.findall("[A-Za-z]", l)) > 3]
            for i in range(0, len(lines), 3):
                chunks.append(" ".join(lines[i:i + 4])); owners.append(g)
        embedder = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2", threads=1)
        vectors = np.array(list(embedder.embed(chunks, batch_size=16)), dtype="float32")
        faiss.normalize_L2(vectors)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        status.update(ready=True, message=f"Ready: {len(chunks)} chunks indexed.")
    except Exception as e:
        status["message"] = f"Startup failed: {e}"
    print(status["message"], flush=True)

def retrieve(question):
    q = np.array(list(embedder.embed([question])), dtype="float32")
    faiss.normalize_L2(q)
    scores, ids = index.search(q, min(30, len(chunks)))
    ranked = {}
    for s, i in zip(scores[0], ids[0]):
        g = owners[i]
        ranked[g] = max(ranked.get(g, 0), float(s))
    # Exact word matches matter for food names such as "karela" or "bajra"
    stop = {"what", "which", "much", "many", "with", "from", "that", "food", "foods", "does", "have",
            "protein", "energy", "calories", "vitamin", "iron", "calcium", "grams", "give", "tell"}
    words = set(re.findall(r"[a-z]{3,}", question.lower())) - stop - {"the", "and", "how", "are", "for", "per", "make", "cook", "recipe", "there"}
    lower = [c.lower() for c in chunks]
    matches = {w: [i for i, c in enumerate(lower) if re.search(rf"\b{w}", c)] for w in words}
    bonus = {}
    for hits in matches.values():
        for i in hits:
            bonus[i] = bonus.get(i, 0) + 1 / len(hits) ** 0.5
    best = {}
    for i, value in bonus.items():
        best[owners[i]] = max(best.get(owners[i], 0), value)
    for g, value in best.items():
        ranked[g] = ranked.get(g, 0) + value
    context, used = "", []
    for g in sorted(ranked, key=ranked.get, reverse=True):
        block = ""
        for n in groups[g]:
            head = f"\n{HEAD_A if n % 2 else HEAD_B}" if len(groups[g]) == 2 else ""
            clean = re.sub(r"[|_~]+", " ", pages[n])
            clean = re.sub(r"[ \t]+", " ", clean)
            block += f"\n[PDF page {n}]{head}\n{clean[:3000]}\n"
        if context and len(context) + len(block) > MAX_CONTEXT:
            break
        context += block
        used += groups[g]
    return context[:MAX_CONTEXT], used

SYSTEM = """You answer questions using the Food Composition Table for Pakistan (2001).
Use only the CONTEXT. If the answer is not there, say so; never invent numbers.
The text comes from OCR of a scan: decimal points may be lost (e.g. 96 meaning 9.6).
Match table rows by Sr number. Say when a value looks doubtful, give units and PDF page numbers.
You only see some pages, so do not claim a food is the highest or lowest in the whole book.
Reply in the language of the question. For medical conditions, suggest seeing a dietitian."""

app = Flask(__name__)

HTML = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Pakistan Food Composition Assistant</title>
<style>body{font:16px system-ui;max-width:720px;margin:auto;padding:16px;background:#f6f8f4;color:#1d2b1f}
textarea{width:100%;box-sizing:border-box;padding:10px;font:inherit}button{padding:10px 24px;margin-top:8px;background:#1f6f43;color:#fff;border:0;border-radius:6px}
#a{white-space:pre-wrap;background:#fff;padding:16px;border-radius:8px;margin-top:16px}</style>
<h2>Pakistan Food Composition Assistant</h2>
<textarea id="q" rows="3" placeholder="e.g. How much iron is in spinach (palak)?"></textarea>
<button id="b">Ask</button><div id="a">Answers come from the 2001 table. Check important values against the page.</div>
<script>
b.onclick=async()=>{b.disabled=true;a.textContent="Searching...";
try{const r=await fetch("ask",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({question:q.value})});
const d=await r.json();a.textContent=d.answer}catch(e){a.textContent="Request failed: "+e}b.disabled=false}
</script>"""

@app.get("/")
def home():
    return HTML

@app.get("/health")
def health():
    return jsonify(status)

@app.post("/ask")
def ask():
    question = str((request.get_json(silent=True) or {}).get("question", "")).strip()[:800]
    if not question:
        return jsonify(answer="Please type a question.")
    if not status["ready"]:
        return jsonify(answer=status["message"] + " Try again shortly.")
    if not os.getenv("GROQ_API_KEY"):
        return jsonify(answer="GROQ_API_KEY is not set.")
    context, used = retrieve(question)
    try:
        reply = Groq().chat.completions.create(
            model=MODEL, temperature=0.1, max_completion_tokens=1500,
            messages=[{"role": "system", "content": SYSTEM},
                      {"role": "user", "content": f"CONTEXT:{context}\n\nQUESTION: {question}"}])
        answer = reply.choices[0].message.content or "No answer was returned. Please try again."
    except Exception as e:
        return jsonify(answer=f"Groq error: {e}")
    return jsonify(answer=f"{answer}\n\nPages searched: {', '.join(map(str, used))}")

# Build in the background so Render sees the port open straight away
threading.Thread(target=build_index, daemon=True).start()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 10000)))
