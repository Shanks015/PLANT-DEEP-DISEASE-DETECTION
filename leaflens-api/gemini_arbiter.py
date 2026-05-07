import os
import io
import json
import google.generativeai as genai
from PIL import Image

class GeminiArbiter:
    """
    Uses Gemini 1.5 Flash to validate if an image contains a leaf
    and provide a high-confidence species/disease hint.
    """
    
    def __init__(self, api_key=None):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        self.model = None
        if self.api_key:
            try:
                genai.configure(api_key=self.api_key)
                self.model = genai.GenerativeModel('gemini-3-flash-preview')
            except Exception as e:
                print(f" Initialization error: {e}")

    def identify_leaf(self, image_bytes: bytes, valid_classes: list[str] = None) -> dict:
        """
        Calls to identify the leaf and disease, constrained by valid_classes.
        """
        if not self.model:
            print("....")
            return {"error"}

        try:
            image = Image.open(io.BytesIO(image_bytes))
            
            class_list_str = "\n".join([f"- {c}" for c in valid_classes]) if valid_classes else "Any species/disease"
            
            prompt = f"""
            You are an expert plant pathologist. Analyze this image.
            
            1. Is this a plant leaf? (True/False)
            2. If it is a leaf, identify which of these specific categories it belongs to:
            {class_list_str}
            
            3. If it is NOT a leaf, explain what it is clearly.
            
            Return ONLY a JSON object with this format:
            {{
                "is_leaf": boolean,
                "predicted_class": "the exact string from the list above, or 'None' if not a leaf",
                "explanation": "Brief reasoning for your choice"
            }}
            """
            
            response = self.model.generate_content([prompt, image])
            text = response.text.strip()
            print(f"Raw Response: {text}")
            
            if "```json" in text:
                text = text.split("```json")[1].split("```")[0].strip()
            elif "```" in text:
                text = text.split("```")[1].split("```")[0].strip()
            
            data = json.loads(text)
            #print(f"[GeminiArbiter] Parsed Data: {data}")
            return data
        except Exception as e:
            print(f"[GeminiArbiter] ERROR during identification: {e}")
            return {"error": str(e), "is_leaf": True, "predicted_class": None}
