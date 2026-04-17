import json
import os
from pathlib import Path
from typing import Optional, List, Dict
import numpy as np
from app.src.embedder import Embedder

class SemanticCache:
    def __init__(self, cache_path: str = "app/data/cache/query_cache.json", threshold: float = 0.92):
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.threshold = threshold
        self.embedder = Embedder()
        self.cache_data = self._load_cache()

    def _load_cache(self) -> List[Dict]:
        if self.cache_path.exists():
            try:
                with open(self.cache_path, "r") as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError):
                return []
        return []

    def get_cached_answer(self, question: str) -> Optional[str]:
        if not self.cache_data:
            return None
      
        query_vector = self.embedder.embed([question])[0]
        
      
        for entry in self.cache_data:
            cached_vector = np.array(entry["embedding"])
            
            
            norm_q = np.linalg.norm(query_vector)
            norm_c = np.linalg.norm(cached_vector)
            similarity = np.dot(query_vector, cached_vector) / (norm_q * norm_c)
            
            if similarity >= self.threshold:
                return entry["answer"]
        
        return None

    def update_cache(self, question: str, answer: str):
      
        embedding = self.embedder.embed([question])[0]
        
        new_entry = {
            "question": question,
            "answer": answer,
            "embedding": embedding.tolist()
        }
        
        self.cache_data.append(new_entry)
        
        with open(self.cache_path, "w") as f:
            json.dump(self.cache_data, f, indent=4)