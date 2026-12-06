from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title = "Cyber Analyzer API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def home():
    return {
        "message" : "Backend FastAPI working"
    }

@app.get("/api/users")
def get_users():
    return [
        {"id" : 1, "name" : "Juan"}
    ]

@app.get("/api/decision-trees")
def decision_trees():
    return {"message": "Decision Trees: tot funcionant bé"}

@app.get("/api/knn")
def knn():
    return {"message": "KNN: tot funcionant bé"}

@app.get("/api/kmeans")
def kmeans():
    return {"message": "K-Means: tot funcionant bé"}