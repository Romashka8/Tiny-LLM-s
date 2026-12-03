# --------------------------------------------------------------------------------------

from collections import Counter

# --------------------------------------------------------------------------------------


class BPE:
    def __init__(self, vocab_size: int):
        self.vocab_size = vocab_size
        self.merges = []
        self.alph = []
        self.id2token = {}
        self.token2id = {}

    def fit(self, text: str):
        self.alph = sorted(set(text))
        tokens = list(text)

        while len(self.alph) < self.vocab_size:
            pairs = self._count_pairs(tokens)
            if not pairs:
                break

            max_pair = self._get_best_pair(tokens, pairs)
            new_token = "".join(max_pair)

            self.alph.append(new_token)
            self.merges.append(max_pair)
            tokens = self._squeeze_tokens(tokens, max_pair)

        self.id2token = {i: self.alph[i] for i in range(len(self.alph))}
        self.token2id = {j: i for i, j in self.id2token.items()}
        return self.alph

    def encode(self, text: str) -> list:
        text = list(text)
        encoded = []

        old_token = 0
        while old_token < len(text):
            new_tokens = [t for t in self.alph if t.startswith(text[old_token])]
            new_tokens.sort(key=lambda x: len(x), reverse=True)

            for k in new_tokens:
                if k == "".join(text[old_token : old_token + len(k)]):
                    encoded.append(self.token2id[k])
                    old_token += len(k)
                    break

        return encoded

    def decode(self, token_ids: list) -> list:
        decoded = []

        for ids in token_ids:
            decoded.append(self.id2token[ids])

        return "".join(decoded)

    def _count_pairs(self, tokens: list) -> dict:
        pairs = zip(tokens, tokens[1:])
        return Counter(pairs)

    def _get_best_pair(self, tokens: list, pair_count: dict) -> tuple:
        max_pair = max(pair_count.values())
        for pair in zip(tokens, tokens[1:]):
            if pair_count[pair] == max_pair:
                return pair

    def _squeeze_tokens(self, tokens: list, max_pair: tuple):
        tokens_upd = []
        i = 0

        while i < len(tokens):
            if i < len(tokens) - 1 and (tokens[i], tokens[i + 1]) == max_pair:
                tokens_upd.append(tokens[i] + tokens[i + 1])
                i += 2
            else:
                tokens_upd.append(tokens[i])
                i += 1

        return tokens_upd


# --------------------------------------------------------------------------------------
