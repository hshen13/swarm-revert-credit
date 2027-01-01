
PROCESSOR = "swarm.ours_a16_logits:FirstTokenProcessor"

def factual_options(row):
    return {"label": row["cell"], "initial_board": row["waves"][0]["board_before"],
            "triggered_relay": True, "train_answerer": True}
