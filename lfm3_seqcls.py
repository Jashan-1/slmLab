"""LFM3 has no sequence-classification class in transformers yet; register one built the way Qwen3's is
(GenericForSequenceClassification: a linear `score` head on the last non-pad token). Import before from_pretrained."""

from transformers import AutoModelForSequenceClassification
from transformers.modeling_layers import GenericForSequenceClassification
from transformers.models.lfm3.configuration_lfm3 import Lfm3Config
from transformers.models.lfm3.modeling_lfm3 import Lfm3PreTrainedModel


class Lfm3ForSequenceClassification(GenericForSequenceClassification, Lfm3PreTrainedModel):
    pass


AutoModelForSequenceClassification.register(Lfm3Config, Lfm3ForSequenceClassification, exist_ok=True)
