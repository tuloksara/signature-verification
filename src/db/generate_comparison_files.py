import itertools
import random
from data import load_db


GENUINE_LABEL = 0.0   # match DeepSignDB comparison files
FORGERY_LABEL = 1.0


def generate_comparison_file(signatures, output_file, random_seed=0):
    rng = random.Random(random_seed)

    users = {}
    for signature in signatures:
        user_id = str(signature.user_id)
        users.setdefault(user_id, {'g': [], 's': []})[signature.origin].append(signature.signature_id)

    gg_pairs, gf_pairs = [], []
    for user_id in sorted(users):
        genuines, forgeries = users[user_id]['g'], users[user_id]['s']
        gg_pairs.extend(itertools.combinations(genuines, 2))
        gf_pairs.extend(itertools.product(genuines, forgeries))

    per_class = min(len(gg_pairs), len(gf_pairs))
    selected_gg = rng.sample(gg_pairs, per_class)
    selected_gf = rng.sample(gf_pairs, per_class)

    gg_lines = [(a, b, GENUINE_LABEL) for a, b in selected_gg]
    gf_lines = [(a, b, FORGERY_LABEL) for a, b in selected_gf]

    lines = [item for pair in zip(gg_lines, gf_lines) for item in pair]

    with open(output_file, 'w') as f:
        for a, b, label in lines:
            f.write(f"{a} {b} {label}\n")

    print(f"Saved file as: {output_file}")


dev_signatures, eval_signatures = load_db()

generate_comparison_file(dev_signatures, "train_pairs.txt")