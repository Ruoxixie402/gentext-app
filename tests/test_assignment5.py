"""No-download unit tests for format reward, policy gradients, and API errors."""
from types import SimpleNamespace
import pytest
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient
from assignment5.reward import format_reward
from assignment5.rl_core import completion_log_probability, reinforce_loss

@pytest.mark.parametrize("output,score", [
    ("Answer: Here are some useful words [END]",1.0),
    ("Answer: Short [END]",0.8),
    ("Answer: missing closing marker",0.6),
    ("missing prefix [END]",0.4),
    ("not formatted",0.0),
    ("three content words",0.2),
])
def test_reward(output,score):
    assert format_reward(output) == pytest.approx(score)

class TinyLM(torch.nn.Module):
    """Trainable 3-token categorical predictor for gradient verification."""
    def __init__(self):
        super().__init__()
        self.parameters_vector = torch.nn.Parameter(torch.tensor([0.3,0.1,-0.4]))
    def forward(self,input_ids):
        batch,length = input_ids.shape
        return SimpleNamespace(logits=self.parameters_vector.expand(batch,length,3))

def test_score_function_loss_has_nonzero_gradients():
    model = TinyLM()
    ids = torch.tensor([[0,1,2]])
    logprob = completion_log_probability(model,ids,prompt_length=1)
    expected = torch.log_softmax(model.parameters_vector,dim=0)[1:].sum()
    assert torch.allclose(logprob,expected)
    loss = reinforce_loss(logprob,logprob.detach(),score=1.0,baseline=0.0,kl_weight=0.02)
    loss.backward()
    assert model.parameters_vector.grad is not None
    assert torch.isfinite(model.parameters_vector.grad).all()
    assert model.parameters_vector.grad.abs().sum() > 0

def test_invalid_prompt_boundary():
    with pytest.raises(ValueError):
        completion_log_probability(TinyLM(),torch.tensor([[0,1]]),2)

def test_missing_checkpoint_returns_503(monkeypatch,tmp_path):
    from app.assignment5_api import router,load_rl_checkpoint
    monkeypatch.setenv("ASSIGNMENT5_MODEL_DIR",str(tmp_path))
    load_rl_checkpoint.cache_clear()
    test_app = FastAPI()
    test_app.include_router(router)
    response = TestClient(test_app).post("/generate_with_llm",
                   json={"start_word":"Hello","length":5})
    assert response.status_code == 503
    assert "checkpoint" in response.text

def test_empty_question_fails():
    from app.assignment5_api import router
    test_app = FastAPI()
    test_app.include_router(router)
    response = TestClient(test_app).post("/generate_with_llm",
                   json={"start_word":"   ","length":5})
    assert response.status_code == 400
