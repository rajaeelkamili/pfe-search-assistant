import pytest

from portfolio_retrieval import search_portfolio


@pytest.mark.parametrize(
    "query, expected",
    [
        ("MLflow FastAPI Docker déploiement", "mlops_deployment.md"),
        ("LSTM sentiment overfitting early stopping", "sentiment_lstm.md"),
        ("Titanic survie classification", "titanic.md"),
    ],
)
def test_expected_project_is_retrieved(query, expected):
    assert expected in [r["source"] for r in search_portfolio(query)]


def test_top_k_is_respected():
    assert len(search_portfolio("PyTorch", top_k=2)) == 2
