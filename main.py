import base64
import json
import os
import re
from contextlib import asynccontextmanager
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from huggingface_hub import InferenceClient
from datasets import load_dataset
from rapidfuzz import process

HF_TOKEN = os.getenv("HF_TOKEN")
MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"

client = None
df = None
food_names = []

SYNONYMS = {
    "roti": "Chapati/Roti",
    "phulka": "Chapati/Roti",
    "chapati": "Chapati/Roti",
    "butter naan": "Butternaan",
    "naan": "Butternaan",
    "dahi": "Curd",
    "yogurt": "Curd",
    "raita": "Curd",
    "chai": "Hot tea (Garam Chai)",
    "tea": "Hot tea (Garam Chai)",
    "lassi": "Sweet Lassi (Meethi lassi)",
    "anda bhurji": "Scrambled egg (Ande ki bhurji)",
    "boiled egg": "Boiled egg (Ubla anda)",
}

@asynccontextmanager
async def lifespan(app: FastAPI):
    global client, df, food_names
    client = InferenceClient(api_key=HF_TOKEN)
    ds = load_dataset("adarshzolekar/foods-nutrition-dataset", split="train")
    df = ds.to_pandas()
    food_names = df["Food Items"].tolist()
    yield

app = FastAPI(title="Indian Food & Thali Nutrition API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def health_check():
    return {"status": "online", "dataset_items": len(food_names)}

@app.post("/analyze-plate")
async def analyze_plate(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload a valid image file.")

    image_bytes = await file.read()
    img_b64 = base64.b64encode(image_bytes).decode("utf-8")

    prompt = """
    Inspect this Indian food image (single dish or full platter/thali).
    Identify every distinct food item visible.
    Return ONLY a valid JSON list of objects with these exact keys:
    - "dish_name": standard English/Indian name of the dish
    - "count": integer number of pieces or bowls visible (default 1)
    - "alternatives": list of up to 2 look-alike Indian dishes if it is an ambiguous gravy/curry, otherwise []
    """

    try:
        response = client.chat.completions.create(
            model=MODEL_ID,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{file.content_type};base64,{img_b64}"},
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            max_tokens=512,
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Vision model error: {str(e)}")

    raw_output = response.choices[0].message.content
    json_match = re.search(r"\[.*\]", raw_output, re.DOTALL)
    if not json_match:
        return {"items": [], "totals": {"calories_kcal": 0, "protein_g": 0, "carbs_g": 0, "fat_g": 0}}

    detected_items = json.loads(json_match.group(0))

    results = []
    totals = {"calories_kcal": 0.0, "protein_g": 0.0, "carbs_g": 0.0, "fat_g": 0.0}

    for item in detected_items:
        raw_dish = item.get("dish_name", "").strip()
        count = max(1, int(item.get("count", 1)))
        alternatives = item.get("alternatives", [])

        lookup_name = SYNONYMS.get(raw_dish.lower(), raw_dish)
        best_match, score, idx = process.extractOne(lookup_name, food_names)

        entry = {
            "detected_dish": raw_dish,
            "count": count,
            "alternatives": alternatives,
            "matched_dataset_item": None,
            "match_confidence": round(score, 1),
            "nutrition": None,
        }

        if score >= 65:
            row = df.iloc[idx]
            kcal = round(float(row["Energy kcal"]) * count, 1)
            protein = round(float(row["Protein(g)"]) * count, 1)
            carbs = round(float(row["Carbs"]) * count, 1)
            fat = round(float(row["Fat(g)"]) * count, 1)

            entry["matched_dataset_item"] = row["Food Items"]
            entry["nutrition"] = {
                "calories_kcal": kcal,
                "protein_g": protein,
                "carbs_g": carbs,
                "fat_g": fat,
            }

            totals["calories_kcal"] = round(totals["calories_kcal"] + kcal, 1)
            totals["protein_g"] = round(totals["protein_g"] + protein, 1)
            totals["carbs_g"] = round(totals["carbs_g"] + carbs, 1)
            totals["fat_g"] = round(totals["fat_g"] + fat, 1)

        results.append(entry)

    return {"items": results, "totals": totals}
