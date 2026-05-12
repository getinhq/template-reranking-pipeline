# pyrefly: ignore [missing-import]
import pytest
from reranker import RerankingPipeline

@pytest.fixture(scope="module")
def pipeline():
    return RerankingPipeline()

def test_reranking_accuracy(pipeline):
    query = "How do I reset my password?"
    
    # A mock "Candidate Set" returned from a vector database. 
    # Notice that the truly correct answer is buried near the bottom!
    documents = [
        "To change your profile picture, navigate to the settings page.",
        "Your password must contain at least 8 characters and a number.",
        "If you are locked out of your account, you must contact support.",
        "We value your security and use advanced encryption to protect your data.",
        "A password manager can help you store your credentials securely.",
        "To log in, enter your email and password on the home page.",
        "If you forgot your password, click 'Forgot Password' on the login screen to receive a reset link.", # THE CORRECT ANSWER
        "Update your billing information in the account portal."
    ]
    
    # Rerank to grab the top 2
    top_docs = pipeline.rerank_documents(query, documents, top_k=2)
    
    assert top_docs is not None, "rerank_documents must return a list"
    assert len(top_docs) == 2, f"Should return exactly top_k documents, got {len(top_docs)}"
    
    # The CrossEncoder should be smart enough to pull the correct document to the #1 spot
    assert "Forgot Password" in top_docs[0], "The reranker failed to elevate the most relevant document to the top!"

def test_sorting_order(pipeline):
    query = "What is the capital of France?"
    documents = [
        "The Eiffel Tower is in Paris.",
        "France is a country in Europe.",
        "Paris is the capital of France.",
        "Lyon is a city in France."
    ]
    
    # Rerank all 4
    top_docs = pipeline.rerank_documents(query, documents, top_k=4)
    
    assert len(top_docs) == 4
    # "Paris is the capital of France" should be definitively first
    assert "Paris is the capital of France." == top_docs[0]
