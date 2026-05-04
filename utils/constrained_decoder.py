import numpy as np
from typing import List, Dict, Set
import re

class ScriptConstrainedDecoder:
    """
    Implements script-aware constrained decoding for code-switched Hindi-English.
    Prevents the 'tnasition' problem where scripts flip mid-word.
    """
    def __init__(self, tokenizer, latin_range: Tuple[int, int] = (0x0000, 0x007F), 
                 devanagari_range: Tuple[int, int] = (0x0900, 0x097F)):
        self.tokenizer = tokenizer
        self.vocab = tokenizer.get_vocab()
        self.id_to_token = {v: k for k, v in self.vocab.items()}
        
        # Categorize tokens by script
        self.latin_tokens = self._filter_tokens_by_range(latin_range)
        self.devanagari_tokens = self._filter_tokens_by_range(devanagari_range)
        
        # Script States
        self.STATE_LATIN = "LATIN"
        self.STATE_DEVANAGARI = "DEVANAGARI"
        self.STATE_NEUTRAL = "NEUTRAL" # Punctuation, special tokens, spaces

    def _filter_tokens_by_range(self, unicode_range: Tuple[int, int]) -> Set[int]:
        tokens = set()
        start, end = unicode_range
        for token_id, token_text in self.id_to_token.items():
            # Check if any character in the token is within the range
            # (In practice, we look for majority script)
            if any(start <= ord(c) <= end for c in token_text):
                tokens.add(token_id)
        return tokens

    def get_allowed_tokens(self, current_prefix: str) -> List[int]:
        """
        Returns a list of allowed token IDs based on the current script state.
        """
        # Determine current state from prefix
        state = self._determine_state(current_prefix)
        
        if state == self.STATE_LATIN:
            # Allow Latin tokens + Neutral (spaces, punct) + Transitions at word boundaries
            allowed = self.latin_tokens.union(self._get_neutral_tokens())
            # Logic: If last token was a word-ender, we can switch
            if current_prefix.endswith(" "):
                allowed = allowed.union(self.devanagari_tokens)
        elif state == self.STATE_DEVANAGARI:
            allowed = self.devanagari_tokens.union(self._get_neutral_tokens())
            if current_prefix.endswith(" "):
                allowed = allowed.union(self.latin_tokens)
        else:
            # Neutral state: allow everything
            allowed = set(self.vocab.values())
            
        return list(allowed)

    def _determine_state(self, prefix: str) -> str:
        if not prefix:
            return self.STATE_NEUTRAL
        
        # Look at the last non-space character
        last_word = prefix.split()[-1] if prefix.split() else ""
        if not last_word:
            return self.STATE_NEUTRAL
            
        if any(0x0900 <= ord(c) <= 0x097F for c in last_word):
            return self.STATE_DEVANAGARI
        if any(0x0000 <= ord(c) <= 0x007F for c in last_word):
            return self.STATE_LATIN
            
        return self.STATE_NEUTRAL

    def _get_neutral_tokens(self) -> Set[int]:
        # Tokens like ' ', '.', ',', etc.
        return set([v for k, v in self.vocab.items() if re.match(r'^[\s\d\W]+$', k)])

    def decode_step(self, logits: np.ndarray, current_prefix: str) -> np.ndarray:
        """
        Apply constraints to the logits before softmax/sampling.
        """
        allowed_ids = self.get_allowed_tokens(current_prefix)
        
        # Mask disallowed tokens
        mask = np.full(logits.shape, -np.inf)
        mask[allowed_ids] = 0
        
        constrained_logits = logits + mask
        return constrained_logits
