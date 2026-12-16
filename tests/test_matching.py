import pytest
from fastapi.testclient import TestClient

from api import app
from matching import analyze_match, extract_keywords, load_profile

README_OFFER = "Stage PFE en Machine Learning, PyTorch, Docker, deployment MLOps, RAG systems"


@pytest.fixture(scope="module")
def profile():
    return load_profile()


def test_readme_example_is_reproducible(profile):
    result = analyze_match(README_OFFER, profile)
    assert result["matched_skills"] == ["Docker", "Machine Learning", "PyTorch", "RAG"]
    assert result["potential_gaps"] == ["deployment", "mlops", "systems"]
    assert result["match_score"] == pytest.approx(36.1, abs=0.5)


def test_missing_skill_is_reported_as_a_gap(profile):
    result = analyze_match("Docker et Kubernetes", profile)
    assert "kubernetes" in result["potential_gaps"]
    assert "Docker" in result["matched_skills"]


def test_relevant_offer_scores_higher_than_unrelated_one(profile):
    relevant = analyze_match(README_OFFER, profile)["match_score"]
    unrelated = analyze_match("Assistant comptable, facturation et paie", profile)["match_score"]
    assert relevant > unrelated


def test_keywords_keep_accents_and_drop_final_dot():
    assert "appréciée" in extract_keywords("Expérience appréciée.")


def test_analyze_endpoint():
    client = TestClient(app)
    response = client.post("/analyze", json={"description": README_OFFER})
    assert response.status_code == 200
    assert "PyTorch" in response.json()["matched_skills"]
    assert client.post("/analyze", json={}).status_code == 422
