
"""Pakistan Food Composition RAG: Streamlit + FAISS + FastEmbed + Groq."""

import os
import re

import faiss
import numpy as np
import pypdfium2 as pdfium
import streamlit as st
from groq import Groq

PDF_PATH = os.getenv("PDF_PATH", "food_table.pdf")
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
MAX_CONTEXT = 9000

HEAD_A = (
    "Columns: Sr | English | Urdu | Scientific | Energy kcal | "
    "Moisture g | Protein g | Fat g | Carbohydrate g | Fibre g | Ash g (per 100 g)"
)

HEAD_B = (
    "Columns: Sr | Calcium mg | Phosphorus mg | Iron mg | Zinc mg | "
    "Iodine ppm | Thiamin mg | Riboflavin mg | Niacin mg | Vit C mg | "
    "Beta-carotene mcg | Vit A RE | Cholesterol mg (per 100 g)"
)

SYSTEM = """You answer questions using the Food Composition Table for Pakistan (2001).
Use only the CONTEXT. If the answer is not there, say so; never invent numbers.
The text comes from OCR of a scan: decimal points may be lost (e.g. 96 meaning 9.6).
Match table rows by Sr number. Say when a value looks doubtful, give units and PDF page numbers.
You only see some pages, so do not claim a food is the highest or lowest in the whole book.
Reply in the language of the question. For medical conditions, suggest seeing a dietitian.
"""


# --------------------------------------------------
# 1. LOAD PDF AND BUILD FAISS INDEX
# --------------------------------------------------

@st.cache_resource(show_spinner=False)
def build_index(pdf_path):

    pages = {}
    groups = []
    chunks = []
    owners = []

    with pdfium.PdfDocument(pdf_path) as pdf:

        if len(pdf) < 67:
            raise ValueError(
                f"Expected at least 67 PDF pages, found {len(pdf)}."
            )

        for n in range(1, 68):

            page = pdf[n - 1]
            text_page = page.get_textpage()

            pages[n] = text_page.get_text_range().replace("\r", "")

            text_page.close()
            page.close()

    if sum(map(len, pages.values())) < 5000:
        raise RuntimeError(
            "PDF has no usable text layer. Please use food_table.pdf."
        )

    n = 1

    while n <= 67:

        if 13 <= n <= 45 and n % 2 == 1:
            groups.append((n, n + 1))
            n += 2
        else:
            groups.append((n,))
            n += 1

    # Extract text chunks
    for g, group in enumerate(groups):

        lines = [
            line for line in pages[group[0]].splitlines()
            if len(re.findall("[A-Za-z]", line)) > 3
        ]

        for i in range(0, len(lines), 3):
            chunks.append(" ".join(lines[i:i + 4]))
            owners.append(g)

    if not chunks:
        raise RuntimeError("No searchable text chunks were extracted.")

    from fastembed import TextEmbedding

    embedder = TextEmbedding(
        "sentence-transformers/all-MiniLM-L6-v2",
        threads=1
    )

    vectors = np.array(
        list(embedder.embed(chunks, batch_size=16)),
        dtype="float32"
    )

    faiss.normalize_L2(vectors)

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    return {
        "pages": pages,
        "groups": groups,
        "chunks": chunks,
        "owners": owners,
        "embedder": embedder,
        "index": index
    }


# --------------------------------------------------
# 2. RETRIEVAL
# --------------------------------------------------

def retrieve(question, data):

    embedder = data["embedder"]
    index = data["index"]
    chunks = data["chunks"]
    owners = data["owners"]
    groups = data["groups"]
    pages = data["pages"]

    q = np.array(
        list(embedder.embed([question])),
        dtype="float32"
    )

    faiss.normalize_L2(q)

    scores, ids = index.search(q, min(30, len(chunks)))

    ranked = {}

    for score, i in zip(scores[0], ids[0]):

        if i < 0:
            continue

        g = owners[i]
        ranked[g] = max(ranked.get(g, 0), float(score))

    stop = {
        "what", "which", "much", "many", "with", "from",
        "that", "food", "foods", "does", "have", "protein",
        "energy", "calories", "vitamin", "iron", "calcium",
        "grams", "give", "tell", "the", "and", "how",
        "are", "for", "per", "make", "cook", "recipe",
        "there"
    }

    words = (
        set(re.findall(r"[a-z]{3,}", question.lower()))
        - stop
    )

    lower = [c.lower() for c in chunks]

    bonus = {}

    for word in words:

        hits = [
            i for i, chunk in enumerate(lower)
            if re.search(rf"\b{re.escape(word)}", chunk)
        ]

        if hits:

            weight = 1 / len(hits) ** 0.5

            for i in hits:
                bonus[i] = bonus.get(i, 0) + weight

    best = {}

    for i, value in bonus.items():

        g = owners[i]
        best[g] = max(best.get(g, 0), value)

    for g, value in best.items():
        ranked[g] = ranked.get(g, 0) + value

    context = ""
    used = []

    for g in sorted(ranked, key=ranked.get, reverse=True):

        block = ""

        for n in groups[g]:

            head = (
                f"\n{HEAD_A if n % 2 else HEAD_B}"
                if len(groups[g]) == 2 else ""
            )

            clean = re.sub(r"[|_~]+", " ", pages[n])
            clean = re.sub(r"[ \t]+", " ", clean)

            block += (
                f"\n[PDF page {n}]{head}\n"
                f"{clean[:3000]}\n"
            )

        if context and len(context) + len(block) > MAX_CONTEXT:
            break

        context += block
        used.extend(groups[g])

    return context[:MAX_CONTEXT], used


# --------------------------------------------------
# 3. GROQ API
# --------------------------------------------------

def generate_answer(question, context):

    api_key = os.getenv("GROQ_API_KEY")

    try:
        api_key = st.secrets["GROQ_API_KEY"]
    except Exception:
        pass

    if not api_key:
        return "GROQ_API_KEY is not configured. Add it in Streamlit Secrets."

    client = Groq(api_key=api_key)

    response = client.chat.completions.create(
        model=MODEL,
        temperature=0.1,
        max_completion_tokens=1500,
        messages=[
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": (
                    f"CONTEXT:\n{context}\n\n"
                    f"QUESTION: {question}"
                )
            }
        ]
    )

    return (
        response.choices[0].message.content
        or "No answer was returned. Please try again."
    )


# --------------------------------------------------
# 4. STREAMLIT USER INTERFACE
# --------------------------------------------------

st.set_page_config(
    page_title="Pakistan Food Composition RAG",
    page_icon="🥗",
    layout="centered"
)

st.title("🥗 Pakistan Food Composition Assistant")

st.caption(
    "AI-powered food nutrition assistant using "
    "the Food Composition Table for Pakistan (2001)."
)

st.info(
    "Ask questions about Pakistani foods, nutrients, "
    "vitamins, minerals, protein and calories."
)

# Build the index once and cache it
try:

    with st.spinner(
        "Loading PDF, generating embeddings and building FAISS index..."
    ):
        rag_data = build_index(PDF_PATH)

    st.success(
        f"Knowledge base ready: {len(rag_data['chunks'])} "
        "chunks indexed."
    )

except Exception as e:

    st.error(f"Knowledge base startup failed: {e}")
    st.stop()


# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []


# Display previous conversation
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# User question
question = st.chat_input(
    "Ask about food nutrition... e.g. How much iron is in spinach?"
)

if question:

    st.session_state.messages.append(
        {"role": "user", "content": question}
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        try:

            with st.spinner("Searching food composition data..."):

                context, used_pages = retrieve(question, rag_data)

                if not context:
                    answer = "No relevant information was found in the PDF."
                else:
                    answer = generate_answer(question, context)

                if used_pages:
                    answer += (
                        "\n\n**PDF pages searched:** "
                        + ", ".join(map(str, used_pages))
                    )

            st.markdown(answer)

            st.session_state.messages.append(
                {"role": "assistant", "content": answer}
            )

        except Exception as e:

            error = f"Error generating answer: {e}"

            st.error(error)

            st.session_state.messages.append(
                {"role": "assistant", "content": error}
            )


# Sidebar
with st.sidebar:

    st.header("About")

    st.write("**Knowledge source:**")
    st.write("Food Composition Table for Pakistan (2001)")

    st.write("**Technology:**")
    st.write("- Groq LLM")
    st.write("- FastEmbed")
    st.write("- FAISS")
    st.write("- PyPDFium2")

    st.write(f"**Indexed chunks:** {len(rag_data['chunks'])}")

    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()
