"""Swarlekha AI service: turns a spoken transcript into a structured bill.

Design rules (explain these in interviews):
1. The LLM only EXTRACTS. All checks and arithmetic happen in code.
2. Output is validated with Pydantic. One retry on bad output.
3. Anything the model is unsure about comes back as null + listed in "missing",
   so the app can ask the owner instead of guessing.
4. The owner always confirms before anything is saved (done in the Next.js app).
5. Rate limits and network blips are retried with backoff.

Run:  uvicorn main:app --reload --port 8000
"""
from dotenv import load_dotenv

load_dotenv()

import asyncio
import json
import os
from typing import Literal, Optional

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, ValidationError

# Any OpenAI-compatible provider works (Groq, Gemini OpenAI endpoint, OpenRouter...).
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
SERVICE_KEY = os.getenv("SERVICE_KEY", "")  # shared secret with the Next.js server

app = FastAPI(title="Swarlekha AI service")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class Item(BaseModel):
    name: str
    quantity: Optional[float] = None
    unit: Optional[str] = None
    price: Optional[float] = None


class Bill(BaseModel):
    customer: Optional[str] = None
    items: list[Item] = []
    total: Optional[float] = None
    payment: Optional[Literal["paid", "credit"]] = None
    missing: list[str] = []
    warnings: list[str] = []


class ParseRequest(BaseModel):
    transcript: str = Field(min_length=1, max_length=500)
    language: str = "hi-IN"


SYSTEM_PROMPT = """You extract a shop bill from a spoken sentence by an Indian kirana shopkeeper.
The sentence may be Hindi, Marathi, English or a mix, in Latin or Devanagari letters,
and speech recognition may have mistakes.

Return ONLY a JSON object with these keys:
- customer: string or null. Always write the name in Latin letters (English spelling),
  even if it was spoken or written in Devanagari ("रमेश" -> "Ramesh").
  Keep honorifics out: "Sunita tai" -> "Sunita", "Rahul bhai" -> "Rahul", "Ganesh kaka" -> "Ganesh".
  Marathi often glues "la"/"ला" (to) onto the name: "Vijayla" or "विजयला" means customer "Vijay".
  English: "sold rice to Mahesh", "give Vikas two kilo sugar" -> the customer is Mahesh / Vikas.
- items: list of {name, quantity, unit, price}; use null for anything not said
- total: number in rupees or null
- payment: "paid" or "credit" or null

How to find the total:
- If an amount in rupees is spoken anywhere (with or without the word "total", "rupaye", "ka"),
  that amount is the total of the bill. Ignore greeting or filler words like "hello".
- Quantities like "do kilo" or "dedh kilo" are NOT the total. Only a money amount is.
- Convert number words to digits with this guide (Hindi and Marathi numbers are irregular):
  1 ek, 2 do/don, 3 teen/tin, 4 char, 5 paanch/pach, 6 chhe, 7 saat, 8 aath, 9 nau, 10 das,
  20 bees/vees, 25 pachchis, 30 tees/tis, 35 paitees, 40 chalis, 45 paintalis, 50 pachas/pannas,
  55 pachpan, 60 saath/saaTh/sath, 65 paisath, 70 sattar, 75 pachattar, 80 assi, 90 nabbe,
  100 sau/shambhar, 125 sava sau, 150 dedh sau, 250 dhai sau, 1000 hazaar.
  Combine: "do sau bees" = 220, "ek sau assi" = 180, "ek sau paitees" = 135,
  "teen sau bees" = 320, "saat sau" = 700, "paanch sau" = 500.
- Careful with look-alike numbers: "saath", "saaTh", "sath", "साठ" = 60 (sixty),
  but "saat", "सात" = 7 (seven). Example: "saath rupaye" = 60, "saat rupaye" = 7.
- If you truly cannot work out a number, return null for total instead of guessing.

How to find payment:
- "paid": cash, UPI, rokh, rokhi, mila, payment done. Also "diye"/"dile" when the CUSTOMER
  gave money ("Deepak ne do sau rupaye diye" = paid).
- "diya"/"dila" about goods given to the customer ("Amit ko sabun diya") does NOT mean paid.
  If no cash/UPI/udhaar/khata word is said, payment is null.
- "credit": udhaar, udhar, उधार, उधर, baad mein, khata, later, dega
  (speech recognition often writes "udhaar" as "udhar" or "उधर"; in a sale sentence it means credit)

Rules:
- If a detail was truly not said, use null. Do not invent customers or amounts.
- NEVER add up item prices yourself. Only convert numbers that were spoken.
- Do not add keys other than the ones above.
"""


def require_key(x_service_key: str = Header(default="")) -> None:
    if SERVICE_KEY and x_service_key != SERVICE_KEY:
        raise HTTPException(status_code=401, detail="bad service key")


async def call_llm(messages: list[dict]) -> str:
    if not LLM_API_KEY:
        raise HTTPException(status_code=500, detail="LLM_API_KEY not set")
    resp = None
    async with httpx.AsyncClient(timeout=30) as client:
        for attempt in range(4):  # retry on rate limits and short network failures
            try:
                resp = await client.post(
                    f"{LLM_BASE_URL}/chat/completions",
                    headers={"Authorization": f"Bearer {LLM_API_KEY}"},
                    json={
                        "model": LLM_MODEL,
                        "messages": messages,
                        "temperature": 0,
                        "response_format": {"type": "json_object"},
                    },
                )
            except httpx.TransportError as exc:  # DNS errors, timeouts, dropped connection
                if attempt == 3:
                    raise HTTPException(status_code=503, detail=f"cannot reach LLM: {exc}")
                await asyncio.sleep(2 ** attempt)
                continue
            if resp.status_code != 429:
                break
            wait = float(resp.headers.get("retry-after", 2 ** attempt))
            await asyncio.sleep(min(wait, 10) + 0.5)
    if resp is None or resp.status_code != 200:
        code = resp.status_code if resp is not None else "none"
        body = resp.text[:300] if resp is not None else ""
        raise HTTPException(status_code=502, detail=f"LLM error {code}: {body}")
    return resp.json()["choices"][0]["message"]["content"]


def check_bill(bill: Bill) -> Bill:
    """Deterministic checks in code, never in the model."""
    missing = []
    if not bill.customer:
        missing.append("customer")
    if bill.total is None:
        missing.append("total")
    if bill.payment is None:
        missing.append("payment")
    bill.missing = missing

    prices = [i.price for i in bill.items]
    if bill.items and all(p is not None for p in prices) and bill.total is not None:
        item_sum = sum(prices)  # type: ignore[arg-type]
        if abs(item_sum - bill.total) > 0.01:
            bill.warnings.append(f"item prices add up to {item_sum:g}, but total is {bill.total:g}")
    if bill.total is not None and bill.total <= 0:
        bill.warnings.append("total should be more than zero")
    if bill.total is not None and 0 < bill.total < 10:
        bill.warnings.append("total is very small, please confirm the amount")
    return bill


async def parse_transcript(transcript: str, language: str = "hi-IN") -> Bill:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Language hint: {language}\nSentence: {transcript}"},
    ]
    last_error = ""
    for attempt in range(2):  # one retry on bad output
        raw = await call_llm(messages)
        try:
            bill = Bill.model_validate(json.loads(raw))
            return check_bill(bill)
        except (json.JSONDecodeError, ValidationError) as exc:
            last_error = str(exc)[:300]
            messages += [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": f"Invalid output ({last_error}). Return only valid JSON in the required shape."},
            ]
    raise HTTPException(status_code=422, detail=f"model output invalid: {last_error}")


@app.get("/health")
async def health() -> dict:
    return {"ok": True, "model": LLM_MODEL}


@app.post("/parse", response_model=Bill, dependencies=[Depends(require_key)])
async def parse(req: ParseRequest) -> Bill:
    return await parse_transcript(req.transcript, req.language)