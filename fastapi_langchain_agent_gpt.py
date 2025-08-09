"""
FastAPI + LangChain agent skeleton for the agentic data-analyst API.

Features (step 1 skeleton):
- POST /api/ accepts questions.txt (required) and 0..n other files (multipart/form-data)
- Saves uploads into a per-request temporary directory
- Dynamically builds LangChain Tools bound to the request tempdir so tools can access uploaded files
- Creates a LangChain agent (ZERO_SHOT_REACT_DESCRIPTION) that may call the tools
- Enforces a 180-second (3 minute) overall timeout for processing
- Helpers: simple Wikipedia scraper, DuckDB SQL runner, scatterplot generator that returns a base64 WebP data URI

This file is a starting point. The tools are intentionally conservative and meant to be replaced with
production-grade parsing, security checks, and quotas. See comments for extension points.

Run:
  pip install fastapi uvicorn langchain openai duckdb requests beautifulsoup4 matplotlib pillow numpy
  uvicorn fastapi_langchain_agent:app --host 0.0.0.0 --port 8000

Environment:
  - OPENAI_API_KEY (if you use OpenAI via langchain.chat_models.ChatOpenAI)
  - OPENAI_MODEL (optional, defaults to gpt-4o if available)

"""

import os
import tempfile
import shutil
import asyncio
import json
import base64
from io import BytesIO
from typing import List, Optional, Dict, Any

import requests
from bs4 import BeautifulSoup
import duckdb
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse

# LangChain imports
from langchain.tools import Tool
from langchain_openai import ChatOpenAI

from langchain.agents import initialize_agent, AgentType

# ----------------- Configuration -----------------
MAX_TOTAL_PROCESS_SECONDS = 180  # 3 minutes
PLOT_MAX_BYTES = 100_000
# -------------------------------------------------

app = FastAPI(title="LangChain Agentic Data Analyst API - Step 1 Skeleton")


# ---------- Utilities ----------
async def save_uploads_to_tmp(uploads: List[UploadFile], tmpdir: str) -> Dict[str, str]:
    """Save UploadFile objects to tmpdir and return mapping filename -> path."""
    saved = {}
    for u in uploads:
        name = os.path.basename(u.filename or "file")
        path = os.path.join(tmpdir, name)
        contents = await u.read()
        with open(path, "wb") as fh:
            fh.write(contents)
        saved[name] = path
    return saved


def encode_plot_image(fig, max_bytes=PLOT_MAX_BYTES):
    """Encode matplotlib figure to WebP data URI, iteratively compress until under max_bytes."""
    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    img = Image.open(buf).convert("RGB")

    quality = 85
    w, h = img.size
    while True:
        out = BytesIO()
        img.save(out, format="WEBP", quality=quality, method=6)
        data = out.getvalue()
        if len(data) <= max_bytes or (w < 50 and quality <= 30):
            break
        if quality > 30:
            quality = max(20, int(quality * 0.8))
        else:
            w = int(w * 0.85)
            h = int(h * 0.85)
            img = img.resize((w, h), Image.LANCZOS)

    b64 = base64.b64encode(data).decode("ascii")
    return f"data:image/webp;base64,{b64}"


# ---------- Request-scoped tool factory ----------
def make_tools_for_request(tmpdir: str, saved_files: Dict[str, str]) -> List[Tool]:
    """Create LangChain Tool objects that capture request-local state (temp dir + saved files).

    IMPORTANT: these tools are created per request so they can see the uploaded files.
    In production, prefer an executor model rather than globals for concurrency safety.
    """

    def list_files(prefix: str = "") -> str:
        """Return JSON list of uploaded filenames (optionally filtered by prefix)."""
        files = [fn for fn in os.listdir(tmpdir) if fn.startswith(prefix)]
        return json.dumps(files)

    def scrape_wikipedia(url: str) -> str:
        """Crude Wikipedia table scraper returning a small JSON summary.

        For production, replace with a strict parser tailored to the target page schema.
        """
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        soup = BeautifulSoup(r.text, "html.parser")
        tables = soup.select("table.wikitable")
        out = []
        for table in tables[:2]:  # limit parsing to first 2 wikitable tables
            rows = []
            for tr in table.select("tr"):
                cells = [td.get_text(strip=True) for td in tr.find_all(["th", "td"])]
                if cells:
                    rows.append(cells)
            out.append(rows)
        return json.dumps({"tables_parsed": len(out), "preview": out[:1]})

    def run_duckdb(sql: str) -> str:
        """Run SQL with duckdb and return up to 100 rows as JSON.

        SECURITY: This trusts the SQL the caller sends. In production restrict capabilities and
        sanitize input to prevent harmful commands.
        """
        con = duckdb.connect(database=":memory:")
        try:
            # load useful extensions; ignore errors if already available
            try:
                con.execute("INSTALL httpfs; LOAD httpfs;")
                con.execute("INSTALL parquet; LOAD parquet;")
            except Exception:
                pass
            # Allow read_csv_auto on uploaded CSVs by injecting their local paths into the environment
            # Example: user can run `SELECT * FROM read_csv_auto('uploaded.csv')` where uploaded.csv is in tmpdir
            # We'll set the working directory to tmpdir for convenience
            con.execute(f"SET working_directory TO '{tmpdir}';")
            res = con.execute(sql).fetchall()
            cols = [d.name for d in con.description] if con.description else []
            # limit rows returned
            rows = res[:100]
            return json.dumps({"columns": cols, "rows": rows})
        finally:
            con.close()

    def scatterplot(json_input: str) -> str:
        """Expect JSON with keys: xs (list), ys (list), xlabel, ylabel. Return base64 WebP data URI."""
        try:
            payload = json.loads(json_input)
            xs = np.array(payload.get("xs", []), dtype=float)
            ys = np.array(payload.get("ys", []), dtype=float)
            xlabel = payload.get("xlabel", "x")
            ylabel = payload.get("ylabel", "y")
        except Exception as e:
            raise ValueError(f"Invalid input for scatterplot: {e}")

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(xs, ys)
        if len(xs) >= 2:
            coef = np.polyfit(xs, ys, 1)
            x_line = np.array([xs.min(), xs.max()])
            y_line = coef[0] * x_line + coef[1]
            ax.plot(x_line, y_line, linestyle=":" , linewidth=1.5)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(True)
        uri = encode_plot_image(fig, max_bytes=PLOT_MAX_BYTES)
        return json.dumps({"plot": uri})

    tools = [
        Tool(name="list_files", func=list_files, description="List uploaded files in the request tempdir."),
        Tool(name="scrape_wikipedia", func=scrape_wikipedia, description="Scrape tables from a Wikipedia URL and return JSON."),
        Tool(name="run_duckdb", func=run_duckdb, description="Run SQL against DuckDB (can access uploaded CSVs by filename)."),
        Tool(name="scatterplot", func=scatterplot, description="Create scatterplot from JSON payload and return base64 data URI."),
    ]

    return tools


# ---------- API endpoint ----------
@app.post("/api/")
async def analyze(
    questions: UploadFile = File(..., description="questions.txt must always be present"),
    attachments: Optional[List[UploadFile]] = File(default=None, description="0..n additional files"),
):
    # Basic validation
    if not questions.filename or not questions.filename.lower().endswith(".txt"):
        raise HTTPException(status_code=400, detail="questions.txt must be provided and have a .txt filename")

    tmpdir = tempfile.mkdtemp(prefix="task_")
    try:
        # Save questions.txt
        qbytes = await questions.read()
        qtext = qbytes.decode("utf-8", errors="replace")
        qpath = os.path.join(tmpdir, os.path.basename(questions.filename))
        with open(qpath, "wb") as fh:
            fh.write(qbytes)

        # Save other attachments
        saved_files = {os.path.basename(questions.filename): qpath}
        if attachments:
            more = await save_uploads_to_tmp(attachments, tmpdir)
            saved_files.update(more)

        # Build request-scoped LangChain tools
        tools = make_tools_for_request(tmpdir, saved_files)

        # Initialize LLM & agent (synchronous langchain agent will be executed in threadpool)
        llm_model = os.getenv("OPENAI_MODEL", "gpt-4o")
        llm = ChatOpenAI(model=llm_model, temperature=0)
        agent = initialize_agent(tools, llm, agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION, verbose=False)

        # Run the agent in a thread and enforce overall timeout
        async def run_agent():
            # agent.run is blocking; run it in thread
            return await asyncio.to_thread(agent.run, qtext)

        try:
            result_text = await asyncio.wait_for(run_agent(), timeout=MAX_TOTAL_PROCESS_SECONDS)
        except asyncio.TimeoutError:
            raise HTTPException(status_code=504, detail=f"Processing exceeded {MAX_TOTAL_PROCESS_SECONDS} seconds")

        # Try to parse result as JSON; if it's valid JSON return directly, otherwise return raw string in JSON wrapper
        try:
            parsed = json.loads(result_text)
            return JSONResponse(content=parsed)
        except Exception:
            # Not JSON. Return as text under a key so the client always gets JSON
            return JSONResponse(content={"result": result_text})

    finally:
        # cleanup
        try:
            shutil.rmtree(tmpdir)
        except Exception:
            pass

@app.get('/')
async def simple():
    return {"message" : "server running"}

# If run as a module, provide a quick-run entrypoint for development (not for production)
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("fastapi_langchain_agent:app", host="0.0.0.0", port=8030, reload=True)
