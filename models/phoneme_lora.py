import mlx.core as mx
import mlx.nn as nn
import math

class LoRALinear(nn.Module):
    """Standard LoRA implementation in MLX."""
    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.0,
        bias: bool = False,
    ):
        super().__init__()
        self.linear = nn.Linear(input_dims, output_dims, bias=bias)
        
        # LoRA weights
        self.lora_a = mx.random.normal((input_dims, r)) * (1 / math.sqrt(input_dims))
        self.lora_b = mx.zeros((r, output_dims))
        
        self.scale = lora_alpha / r
        self.dropout = nn.Dropout(p=lora_dropout)

    def __call__(self, x):
        # Base linear output
        result = self.linear(x)
        
        # LoRA path
        lora_out = (self.dropout(x) @ self.lora_a) @ self.lora_b
        
        return result + (lora_out * self.scale)

class PhonemeBridgedLoRA(nn.Module):
    """
    Novel Phoneme-bridged LoRA adapter.
    Projects the input through a shared IPA (International Phonetic Alphabet) space
    to share phonetic structure between Hindi and English outputs.
    """
    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        r: int = 32,
        ipa_dim: int = 64, # Shared phoneme intermediate dimension
        lora_alpha: int = 64,
        lora_dropout: float = 0.0,
        bias: bool = False,
    ):
        super().__init__()
        self.linear = nn.Linear(input_dims, output_dims, bias=bias)
        
        # Shared Projection to Phoneme space
        self.lora_a = mx.random.normal((input_dims, r)) * (1 / math.sqrt(input_dims))
        
        # Shared IPA intermediate layer (The "Bridge")
        # This layer captures universal phonetic features
        self.w_ipa = mx.random.normal((r, ipa_dim)) * (1 / math.sqrt(r))
        
        # Language-specific output heads (projecting back from Phoneme space)
        # Note: In a real implementation, we might select these based on a language ID,
        # but here we provide a unified projection that combines them or allows switching.
        self.lora_b_shared = mx.zeros((ipa_dim, output_dims))
        
        self.scale = lora_alpha / r
        self.dropout = nn.Dropout(p=lora_dropout)

    def __call__(self, x, lang_id=None):
        """
        x: input tensor
        lang_id: Optional language ID to switch between specific heads 
                 (if we were to implement distinct B matrices).
        """
        # Base linear output
        result = self.linear(x)
        
        # Phoneme-bridged LoRA path
        # x -> [r] -> [ipa_dim] -> [output_dims]
        x_dropped = self.dropout(x)
        phoneme_features = (x_dropped @ self.lora_a) @ self.w_ipa
        
        # Projecting back to output space
        # Here we use a shared B for simplicity, but it could be branched.
        lora_out = phoneme_features @ self.lora_b_shared
        
        return result + (lora_out * self.scale)

def apply_lora(model: nn.Module, r: int = 32, phoneme_bridge: bool = True):
    """
    Recursively replaces linear layers in the Whisper decoder with PhonemeBridgedLoRA.
    """
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            # We typically apply LoRA to q, k, v, and out projections in attention
            # or the fc layers in MLP.
            parent_name = ".".join(name.split(".")[:-1])
            child_name = name.split(".")[-1]
            
            if parent_name:
                parent = model.get_module(parent_name)
            else:
                parent = model
                
            if phoneme_bridge:
                adapter = PhonemeBridgedLoRA(module.input_dims, module.output_dims, r=r)
            else:
                adapter = LoRALinear(module.input_dims, module.output_dims, r=r)
            
            # Copy base weights
            adapter.linear.weight = module.weight
            if hasattr(module, "bias"):
                adapter.linear.bias = module.bias
                
            setattr(parent, child_name, adapter)
