import base64
import os
import json
from dotenv import load_dotenv
from openai import OpenAI
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

app = FastAPI()

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def to_data_url(file_content: bytes, mime_type: str) -> str:
    """Convert file content to base64 data URL"""
    b64 = base64.b64encode(file_content).decode("utf-8")
    return f"data:{mime_type};base64,{b64}"

def extract_text_and_items(file_content: bytes, mime_type: str, model="gpt-4o"):
    """Extract receipt data using OpenAI Vision API"""
    data_url = to_data_url(file_content, mime_type)
    prompt = (
        "Extract all text from this receipt. Then return a JSON object with fields:\n"
        "raw_text (string), vendor (string|nullable), datetime (string|nullable), "
        "items (array of {name, qty, unit_price, line_total}), "
        "subtotal, tax, tip, total. If a field is missing, set it null."
    )
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url}}
                ],
            }
        ],
        temperature=0
    )
    return resp.choices[0].message.content

@app.post("/api/extract-receipt")
async def extract_receipt(file: UploadFile = File(...)):
    """Extract text and items from uploaded receipt image"""
    try:
        # Read file content
        content = await file.read()
        
        # Determine MIME type
        file_ext = file.filename.split('.')[-1].lower()
        if file_ext in ['jpg', 'jpeg']:
            mime_type = 'image/jpeg'
        elif file_ext == 'png':
            mime_type = 'image/png'
        else:
            raise HTTPException(status_code=400, detail="Unsupported file type. Please upload JPG or PNG.")
        
        # Extract receipt data
        result_str = extract_text_and_items(content, mime_type)
        
        # Parse JSON response
        # Remove markdown code blocks if present
        result_str = result_str.strip()
        if result_str.startswith("```json"):
            result_str = result_str[7:]
        if result_str.startswith("```"):
            result_str = result_str[3:]
        if result_str.endswith("```"):
            result_str = result_str[:-3]
        
        receipt_data = json.loads(result_str.strip())
        
        return receipt_data
    
    except json.JSONDecodeError as e:
        raise HTTPException(status_code=500, detail=f"Failed to parse OCR response: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "service": "receipt-ocr"}

if __name__ == "__main__":
    # Run server on port 8000
    uvicorn.run(app, host="0.0.0.0", port=8000)