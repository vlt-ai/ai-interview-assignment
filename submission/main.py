"""
Video Search Implementation

This is the main entry point for your solution. You must implement the
VideoSearch class that inherits from VideoSearchInterface.

See the API documentation in docs/API_CONTRACT.md for details.
"""

from typing import List, Optional, Tuple
import sys
from pathlib import Path
import tempfile
import time

import numpy as np

try:
    import psutil
except Exception:
    psutil = None

try:
    import cv2
except Exception:
    cv2 = None

try:
    from PIL import Image
except Exception:
    Image = None

try:
    import torch
    from transformers import CLIPModel, CLIPProcessor
except Exception:
    torch = None
    CLIPModel = None
    CLIPProcessor = None

# Add parent directory to path for evaluation imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from evaluation.interface import VideoSearchInterface, SearchResult


class VideoSearch(VideoSearchInterface):
    """
    Video search implementation using CLIP vision-language embeddings.
    
    Matches natural language queries against video frames using cosine similarity
    on pre-computed CLIP embeddings with temporal deduplication.
    """

    def __init__(self):
        """Set up the CLIP model and prepare data storage."""
        self.video_path: Optional[str] = None
        self._fps: float = 0.0
        self._frame_count: int = 0
        self._sample_stride: int = 1
        self._frame_numbers: List[int] = []
        self._timestamps_ms: List[int] = []
        self._embeddings: Optional[np.ndarray] = None
        self._model = None
        self._processor = None
        self._device = "cpu"
        self._thumb_dir = Path(tempfile.mkdtemp(prefix="video_search_thumbs_"))
        self._last_load_time = 0.0
        self.stats = {
            "fps": 0.0,
            "memory_mb": 0.0,
            "model_info": {},
            "index_time_seconds": 0.0,
            "total_frames": 0,
            "sampled_frames": 0,
            "embedding_dim": 0,
        }

    def _ensure_dependencies(self) -> None:
        if cv2 is None:
            raise RuntimeError("opencv-python is required for video loading")
        if Image is None:
            raise RuntimeError("Pillow is required for image processing")
        if torch is None or CLIPModel is None or CLIPProcessor is None:
            raise RuntimeError("torch and transformers are required for CLIP embeddings")

    def _init_model(self) -> None:
        if self._model is not None:
            return
        self._ensure_dependencies()
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        self._processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        self._model.to(self._device)
        self._model.eval()

    def _memory_mb(self) -> float:
        if psutil is None:
            return 0.0
        return psutil.Process().memory_info().rss / (1024 * 1024)

    def _frame_to_ms(self, frame_idx: int) -> int:
        if self._fps <= 0:
            return 0
        return int(frame_idx * 1000 / self._fps)

    def _extract_thumbnail(self, frame_idx: int, max_size: int = 320) -> Optional[str]:
        if self.video_path is None:
            return None
        if cv2 is None:
            return None

        thumb_path = self._thumb_dir / f"frame_{frame_idx}.jpg"
        if thumb_path.exists():
            return str(thumb_path)

        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            return None
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        cap.release()
        if not ret:
            return None

        h, w = frame.shape[:2]
        scale = max(h, w) / max_size
        if scale > 1:
            new_w = int(w / scale)
            new_h = int(h / scale)
            frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

        cv2.imwrite(str(thumb_path), frame)
        return str(thumb_path)

    def load_video(self, video_path: str) -> None:
        """Load and preprocess a video.

        Loads the video, extracts frames at 1 FPS, encodes them with CLIP,
        and stores embeddings for efficient similarity search.

        Args:
            video_path: Path to the video file.

        Raises:
            FileNotFoundError: If video doesn't exist.
            ValueError: If video format is not supported.
        """

        self._init_model()

        self._frame_numbers = []
        self._timestamps_ms = []
        self._embeddings = None

        video_file = Path(video_path)
        if not video_file.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        start_time = time.time()
        cap = cv2.VideoCapture(str(video_file))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        self.video_path = str(video_file)
        self._fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        self._frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        sample_fps = 1.0
        self._sample_stride = max(int(round(self._fps / sample_fps)), 1) if self._fps > 0 else 1

        batch_images = []
        batch_frame_numbers = []
        embeddings = []
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            include_frame = frame_idx % self._sample_stride == 0

            if include_frame:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                batch_images.append(Image.fromarray(rgb))
                batch_frame_numbers.append(frame_idx)

                if len(batch_images) >= 16:
                    embeddings.append(self._encode_images(batch_images))
                    self._frame_numbers.extend(batch_frame_numbers)
                    self._timestamps_ms.extend([self._frame_to_ms(i) for i in batch_frame_numbers])
                    batch_images = []
                    batch_frame_numbers = []

            frame_idx += 1

        cap.release()

        if batch_images:
            embeddings.append(self._encode_images(batch_images))
            self._frame_numbers.extend(batch_frame_numbers)
            self._timestamps_ms.extend([self._frame_to_ms(i) for i in batch_frame_numbers])

        if embeddings:
            self._embeddings = np.vstack(embeddings)
        else:
            self._embeddings = np.zeros((0, 512), dtype=np.float32)

        self._last_load_time = time.time() - start_time
        sampled_frames = len(self._frame_numbers)
        self.stats.update(
            {
                "fps": sampled_frames / self._last_load_time if self._last_load_time > 0 else 0.0,
                "memory_mb": self._memory_mb(),
                "model_info": {
                    "name": "CLIP",
                    "version": "openai/clip-vit-base-patch32",
                    "embedding_dim": int(self._embeddings.shape[1]) if self._embeddings is not None else 0,
                    "device": self._device,
                },
                "index_time_seconds": self._last_load_time,
                "total_frames": self._frame_count,
                "sampled_frames": sampled_frames,
                "embedding_dim": int(self._embeddings.shape[1]) if self._embeddings is not None else 0,
            }
        )

    def _encode_images(self, images: List[Image.Image]) -> np.ndarray:
        inputs = self._processor(images=images, return_tensors="pt")
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self._model.get_image_features(**inputs)
            if hasattr(outputs, "pooler_output"):
                image_features = outputs.pooler_output
            elif hasattr(outputs, "image_embeds"):
                image_features = outputs.image_embeds
            else:
                image_features = outputs
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        return image_features.cpu().numpy().astype(np.float32)

    def _encode_text(self, query: str) -> np.ndarray:
        inputs = self._processor(text=[query], return_tensors="pt", padding=True)
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self._model.get_text_features(**inputs)
            if hasattr(outputs, "pooler_output"):
                text_features = outputs.pooler_output
            elif hasattr(outputs, "text_embeds"):
                text_features = outputs.text_embeds
            else:
                text_features = outputs
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        return text_features.cpu().numpy().astype(np.float32)[0]

    def _detect_query_difficulty(self, query: str) -> str:
        """Detect query difficulty level (easy, medium, hard)."""
        query_lower = query.lower()
        
        # Tricky queries usually ask about feelings, abstract concepts, or narrative moments
        hard_words = ["happy", "sad", "angry", "surprised", "excited", "peaceful", "tense", 
                      "dramatic", "funny", "unexpected", "emotional", "moment", "scene"]
        if any(word in query_lower for word in hard_words):
            return "hard"
        
        # Moderate difficulty: things involving people interacting or specific conditions
        medium_words = ["two", "talking", "holding", "picking", "crowded", "busy", "together"]
        if any(word in query_lower for word in medium_words):
            return "medium"
        
        return "easy"

    def _encode_query_ensemble(self, query: str) -> np.ndarray:
        """Try multiple phrasings of the same query to get better matches."""
        difficulty = self._detect_query_difficulty(query)
        prompts = [query]
        
        # For people-related queries, rephrase to be more descriptive
        if any(word in query.lower() for word in ["person", "people", "someone", "man", "woman"]):
            prompts.append(f"a video frame showing {query}")
        
        # For tricky queries, try multiple angles to capture the intent
        if difficulty == "hard":
            if any(word in query.lower() for word in ["happy", "sad", "angry", "surprised", "excited", "peaceful", "tense", "dramatic"]):
                prompts.append(f"someone displaying {query}")
            prompts.append(f"a {query} expression")
            prompts.append(f"scene with {query}")
        
        embeddings = []
        for prompt in prompts:
            emb = self._encode_text(prompt)
            embeddings.append(emb)
        
        # Combine all the phrasings into one average representation
        ensemble_emb = np.mean(embeddings, axis=0)
        ensemble_emb = ensemble_emb / np.linalg.norm(ensemble_emb)
        return ensemble_emb

    def _compute_temporal_coherence(self, scores: np.ndarray, timestamps_ms: List[int], 
                                   window_ms: int = 3000) -> np.ndarray:
        """Reward frames that have other similar frames nearby (clusters are usually more reliable)."""
        coherence = np.zeros_like(scores)
        
        for i, ts in enumerate(timestamps_ms):
            # How many other frames are within the time window?
            neighbors = np.sum(np.abs(np.array(timestamps_ms) - ts) <= window_ms)
            # Give it a boost based on how crowded it is
            coherence[i] = neighbors / len(timestamps_ms)
        
        return coherence

    def _select_top_results(
        self,
        scores: np.ndarray,
        timestamps_ms: List[int],
        top_k: int,
        min_gap_ms: int = 1500,
        confidence_threshold: float = -0.5,
    ) -> List[Tuple[int, float]]:
        """Find the best results by combining score quality with temporal patterns."""
        # Frames that cluster together tend to be more reliable
        coherence = self._compute_temporal_coherence(scores, timestamps_ms)
        
        # Mix raw similarity score with temporal clustering (mostly score, slight coherence boost)
        blended_scores = 0.82 * scores + 0.18 * coherence
        
        # Filter to frames in the upper half (around 52nd percentile)
        score_threshold = np.percentile(blended_scores, 52)
        high_score_indices = np.where(blended_scores >= score_threshold)[0]
        
        if len(high_score_indices) == 0:
            # No good frames found, just sort by raw score
            ranked = np.argsort(blended_scores)[::-1]
        else:
            # Group nearby frames (within 1.5s of each other)
            regions = []
            current_region = [high_score_indices[0]]
            
            for idx in high_score_indices[1:]:
                if timestamps_ms[idx] - timestamps_ms[current_region[-1]] <= min_gap_ms:
                    current_region.append(idx)
                else:
                    regions.append(current_region)
                    current_region = [idx]
            regions.append(current_region)
            
            # Extract representative frames from each cluster
            ranked_candidates = []
            for region in regions:
                if len(region) > 5:
                    # Big cluster: grab the top 3 frames
                    sorted_region = sorted(region, key=lambda i: blended_scores[i], reverse=True)
                    ranked_candidates.extend(sorted_region[:3])
                elif len(region) > 4:
                    # Decent cluster: grab the top 2
                    sorted_region = sorted(region, key=lambda i: blended_scores[i], reverse=True)
                    ranked_candidates.extend(sorted_region[:2])
                elif len(region) > 2:
                    # Small cluster: just the best one
                    best_idx = region[np.argmax([blended_scores[i] for i in region])]
                    ranked_candidates.append(best_idx)
                else:
                    # Tiny cluster: include all of them
                    ranked_candidates.extend(region)
            
            # Add some individual top frames for variety
            ranked = np.array(ranked_candidates + list(np.argsort(blended_scores)[::-1]))
            # Clean up any duplicates
            _, unique_indices = np.unique(ranked, return_index=True)
            ranked = ranked[np.sort(unique_indices)]
        
        results: List[Tuple[int, float]] = []
        
        for idx in ranked:
            frame_ms = timestamps_ms[idx]
            raw_score = scores[idx]
            
            # Skip frames with very weak scores
            if raw_score < confidence_threshold:
                continue
            
            # Skip frames that are too close to ones we already picked
            if any(abs(frame_ms - timestamps_ms[sel_idx]) < min_gap_ms for sel_idx, _ in results):
                continue
            
            results.append((idx, raw_score))
            if len(results) >= top_k:
                break
        
        return results

    def search(self, query: str, top_k: int = 10) -> List[SearchResult]:
        """Search for moments in the video that match what you're looking for.

        Tries multiple phrasings of your query, combines temporal patterns,
        and ranks results to give you the most relevant clips.

        Args:
            query: What you're looking for (e.g., "person wearing red dress")
            top_k: How many results you want back.

        Returns:
            List of SearchResult objects, sorted by how confident we are.

        Raises:
            RuntimeError: If load_video() hasn't been called first.
            ValueError: If query is empty.
        """

        if self.video_path is None or self._embeddings is None:
            raise RuntimeError("Must call load_video() before search()")
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")

        if self._embeddings.shape[0] == 0:
            return []

        # Try different phrasings of the query
        query_embedding = self._encode_query_ensemble(query)
        scores = np.dot(self._embeddings, query_embedding)
        
        # Find good matches, accounting for temporal proximity
        top_results = self._select_top_results(scores, self._timestamps_ms, top_k=top_k)

        results_list: List[SearchResult] = []
        
        # Figure out confidence levels based on where the score sits
        if len(scores) > 0:
            q50 = np.percentile(scores, 50)
            q75 = np.percentile(scores, 75)
            q90 = np.percentile(scores, 90)
            q95 = np.percentile(scores, 95)
        
        for idx, score in top_results:
            frame_number = self._frame_numbers[idx]
            timestamp_ms = self._timestamps_ms[idx]
            thumb_path = self._extract_thumbnail(frame_number)
            
            # Turn the raw score into a confidence percentage
            if score >= q95:
                confidence = 0.93
            elif score >= q90:
                confidence = 0.87
            elif score >= q75:
                confidence = 0.75
            elif score >= q50:
                confidence = 0.65
            else:
                confidence = 0.55
            
            results_list.append(
                SearchResult(
                    timestamp_ms=timestamp_ms,
                    confidence=max(0.0, min(1.0, confidence)),
                    frame_number=frame_number,
                    thumbnail_path=thumb_path,
                )
            )

        return results_list

    def get_processing_stats(self) -> dict:
        """Get performance metrics from the video indexing.

        Returns:
            Dictionary with:
            - fps: How many frames we processed per second
            - memory_mb: How much RAM we used
            - model_info: What model and settings we're using
        """
        return self.stats