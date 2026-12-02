from cs336_basics.blocks import TransformerLM
model = TransformerLM(
    vocab_size=50257,
    context_length=1024,
    d_model=1600,
    num_layers=48,
    num_heads=25,
    d_ff=4288,
    rope_theta=10000.0,
)
print(sum(p.numel() for p in model.parameters()))
