import pickle
import analysis

result = analysis.run(*analysis.load())
with open("results.pkl", "wb") as f:
    pickle.dump(result, f)
print("Saved results.pkl")
