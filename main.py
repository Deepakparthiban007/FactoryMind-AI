
import uvicorn

if __name__ == "__main__":
    print("=" * 50)
    print("       FACTORYMIND AI")
    print("       Industrial Intelligence Platform")
    print("=" * 50)
    print("Starting dashboard...") 
    print("Open: http://localhost:8000")
    print("=" * 50)

    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=False
    )
