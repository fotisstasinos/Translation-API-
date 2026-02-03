import argostranslate.translate
import argostranslate.package
from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer
from typing import Dict, Optional
import torch
import os
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class BaseTranslator:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.max_chunk_size = 512  
        
    def _chunk_text(self, text: str) -> list[str]:
        """Splitting text to manageable chunks"""
        words = text.split()
        chunks = []
        current_chunk = []
        current_length = 0
        
        for word in words:
            if current_length + len(word) + 1 > self.max_chunk_size:
                chunks.append(" ".join(current_chunk))
                current_chunk = []
                current_length = 0
            current_chunk.append(word)
            current_length += len(word) + 1
            
        if current_chunk:
            chunks.append(" ".join(current_chunk))
            
        return chunks
        
    def translate_text(self, text: str, source_lang: str, target_lang: str) -> str:
        raise NotImplementedError
        
    def translate_batch(self, input_data: Dict[str, str], source_lang: str, target_lang: str) -> Dict[str, str]:
        results = {}
        for key, text in input_data.items():
            try:
                chunks = self._chunk_text(text)
                translated_chunks = [self.translate_text(chunk, source_lang, target_lang) for chunk in chunks]
                results[key] = " ".join(translated_chunks)
            except Exception as e:
                logger.error(f"Error translating {key}: {str(e)}")
                results[key] = f"Translation error: {str(e)}"
        return results

class ArgosTranslator(BaseTranslator):
    def __init__(self):
        super().__init__()
        self.loaded_pairs = set()
        
    def _ensure_loaded(self, source_lang: str, target_lang: str):
        pair = (source_lang, target_lang)
        if pair not in self.loaded_pairs:
            installed = argostranslate.translate.get_installed_languages()
            if not any(lang.code == source_lang for lang in installed):
                self._install_lang_pair(source_lang, target_lang)
            self.loaded_pairs.add(pair)
            
    def _install_lang_pair(self, src: str, tgt: str):
        try:
            available = argostranslate.package.get_available_packages()
            pkg = next(p for p in available if p.from_code == src and p.to_code == tgt)
            download_path = pkg.download()
            argostranslate.package.install_from_path(download_path)
        except Exception as e:
            logger.error(f"Failed to install {src}-{tgt} pair: {str(e)}")
            raise

    def translate_text(self, text: str, source_lang: str, target_lang: str) -> str:
        self._ensure_loaded(source_lang, target_lang)
        try:
            src_lang = next(lang for lang in argostranslate.translate.get_installed_languages() 
                          if lang.code == source_lang)
            tgt_lang = next(lang for lang in argostranslate.translate.get_installed_languages() 
                          if lang.code == target_lang)
            return src_lang.get_translation(tgt_lang).translate(text)
        except Exception as e:
            logger.error(f"Argos translation failed: {str(e)}")
            raise

class M2M100Translator(BaseTranslator):
    def __init__(self, model_name: str = "facebook/m2m100_418M"):
        super().__init__()
        self.model_name = model_name
        self.model = None
        self.tokenizer = None
        self.max_chunk_size = 256  
        
    def _load_model(self):
        if self.model is None:
            logger.info(f"Loading {self.model_name} on {self.device}")
            self.model = M2M100ForConditionalGeneration.from_pretrained(self.model_name).to(self.device)
            self.tokenizer = M2M100Tokenizer.from_pretrained(self.model_name)
            
    def translate_text(self, text: str, source_lang: str, target_lang: str) -> str:
        self._load_model()
        try:
            self.tokenizer.src_lang = source_lang
            inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=self.max_chunk_size).to(self.device)
            generated = self.model.generate(
                **inputs,
                forced_bos_token_id=self.tokenizer.get_lang_id(target_lang),
                max_length=self.max_chunk_size
            )
            return self.tokenizer.decode(generated[0], skip_special_tokens=True)
        except RuntimeError as e:
            if "CUDA out of memory" in str(e):
                logger.warning("CUDA OOM, falling back to CPU")
                self.device = "cpu"
                self.model.to(self.device)
                return self.translate_text(text, source_lang, target_lang)
            raise