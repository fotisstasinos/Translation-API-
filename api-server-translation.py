from fastapi import FastAPI, Form, HTTPException, UploadFile, File
from fastapi.responses import JSONResponse
from translation_models import ArgosTranslator, M2M100Translator
import json
import logging
from typing import Dict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

translators = {
    'argos': None,
    'm2m100': None
}

def get_translator(translator_type: str):
    if translator_type == 'argos':
        if translators['argos'] is None:
            translators['argos'] = ArgosTranslator()
        return translators['argos']
    elif translator_type == 'm2m100':
        if translators['m2m100'] is None:
            translators['m2m100'] = M2M100Translator()
        return translators['m2m100']
    else:
        raise HTTPException(status_code=400, detail="Invalid translator type")

@app.post("/translate/{translator_type}")
async def translate_files(
    translator_type: str,
    source_lang: str = Form(...),
    target_lang: str = Form(...),
    files: UploadFile = File(...)):
        try:
            translator = get_translator(translator_type)
            
            # Read and process file
            file_content = await files.read()
            input_data = json.loads(file_content.decode('utf-8'))
            
            # Translation
            results = translator.translate_batch(input_data, source_lang, target_lang)
            
            return results
            
        except json.JSONDecodeError:
            raise HTTPException(status_code=400, detail="Invalid JSON format")
        except Exception as e:
            logger.error(f"Translation failed: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Translation error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8002)