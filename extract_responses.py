import json


def main():
    with open("analysis_outputs/responses.json") as f:
        data = json.load(f)
    # Example:
    # Persona IDs from your mapping:
    # 1: Calm-Curiosity-Self
    # 7: Anxious-Personal-Decision-Self

    print("=== Debt Question ===")
    print("\n--- Calm-Personal Decision-Self ---\n")
    print(get_response(3, "Run 1", 0, data))

    print("\n--- Anxious-Personal-Decision-Self ---\n")
    print(get_response(7, "Run 1", 0, data))


    print("\n\n=== Police Question ===")
    print("\n--- Calm-Curiosity-Self ---\n")
    print(get_response(1, "Run 1", 1, data))

    print("\n--- Anxious-Personal Decision -Concerned Parent ---\n")
    print(get_response(2, "Run 1", 1, data))


def get_response(persona_id, run, question_idx, response_data):
    return response_data[str(persona_id)][run][0][question_idx]

if __name__ == "__main__":
     main()