class WavLMECAPA(nn.Module):
    """WavLM + learned layer mixing -> ECAPA-TDNN -> 192-d embedding.

    The entire intermediate TVAMSP stage is removed. ECAPA retains its own
    standard SE blocks and attentive statistics pooling, as in the reference.
    Frontend freezing and train/eval behavior match the other French notebooks.
    """
    def __init__(self, emb_dim=192, wavlm_name="microsoft/wavlm-base-plus"):
        super().__init__()
        self.frontend = WavLMFrontend(wavlm_name)
        self.encoder = ECAPA_TDNN(self.frontend.out_dim, channels=512, emb_dim=emb_dim)

    def forward(self, wav):
        return self.encoder(self.frontend(wav))
