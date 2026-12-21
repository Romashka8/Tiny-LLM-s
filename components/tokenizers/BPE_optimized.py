# --------------------------------------------------------------------------------------

# Оптимизированный вариант BPE.
# Оптимизация заключается в использовании следующего алгоритма:
# Находим наиболее частую пару.
# 1) Через индекс определяем затронутые фрагменты.
# 2) Вычитаем их старые вклады из pair_counts.
# 3) Применяем merge только к этим фрагментам.
# 4) Считаем частоты пар в обновлённых фрагментах и прибавляем новые вклады.
# 5) Обновляем обратный индекс.

# Алгоритм выше - инкрементальное обновление частот.
# Дополнительно для более быстрого получения кандидата с максимальной длиной
# используется очередь с приоритетами.

# --------------------------------------------------------------------------------------

import re
import heapq
from collections import defaultdict

# --------------------------------------------------------------------------------------

class BPE:
    def __init__(self, vocab_size: int,
                 bos_token='<BOS>', eos_token='<EOS>', unk_token='<UNK>'):

        self.vocab_size = vocab_size
        self.bos_token = bos_token
        self.eos_token = eos_token
        self.unk_token = unk_token
        self.specials = [bos_token, eos_token, unk_token]

        self.merges = []
        self.alph = []
        self.id2token = {}
        self.token2id = {}
        self._prefix = {}

    def _split(self, text):
        pattern = '(' + '|'.join(
            re.escape(t) for t in sorted(self.specials, key=len, reverse=True)
        ) + ')'
        return re.split(pattern, text)

    def fit(self, text: str, verbose=True, verbose_every=100):
        parts = self._split(text)

        chars = set(''.join(p for p in parts if p not in self.specials))
        self.alph = self.specials + sorted(chars)
        self.merges = []

        if len(self.alph) > self.vocab_size:
            raise ValueError('vocab_size меньше начального алфавита')

        # Связный список токенов через индексы.
        tokens, prev, nxt = [], [], []

        for part in parts:
            if not part or part in self.specials:
                continue

            start = len(tokens)

            for j, ch in enumerate(part):
                tokens.append(ch)
                prev.append(start + j - 1 if j else -1)
                nxt.append(start + j + 1 if j < len(part) - 1 else -1)

        # Для каждой пары храним позиции её вхождений.
        positions = defaultdict(set)

        for i, j in enumerate(nxt):
            if j != -1:
                positions[(tokens[i], tokens[j])].add(i)

        # Куча: (-частота, первая позиция, версия, пара).
        heap = []
        version = defaultdict(int)

        for pair, idx in positions.items():
            heap.append((-len(idx), min(idx), 0, pair))

        heapq.heapify(heap)

        seen = set(self.alph)
        changed = set()

        # Обновление одной соседней пары.
        def touch(i, add):
            if i == -1 or nxt[i] == -1:
                return

            pair = (tokens[i], tokens[nxt[i]])

            if add:
                positions[pair].add(i)
            else:
                positions[pair].discard(i)

            changed.add(pair)

        while len(self.alph) < self.vocab_size:
            # Получаем самую частую актуальную пару.
            while heap:
                neg_count, first, ver, pair = heapq.heappop(heap)
                if ver == version[pair] and positions[pair]:
                    break
            else:
                break

            new_token = ''.join(pair)

            if new_token not in seen:
                self.alph.append(new_token)
                seen.add(new_token)

            self.merges.append(pair)
            changed.clear()

            # Сливаем только вхождения выбранной пары.
            for i in sorted(positions[pair]):
                if i not in positions[pair]:
                    continue

                j = nxt[i]

                if j == -1 or (tokens[i], tokens[j]) != pair:
                    continue

                left = prev[i]
                right = nxt[j]

                # Удаляем старые соседние пары.
                for pos in (left, i, j):
                    touch(pos, False)

                # Объединяем два токена.
                tokens[i] = new_token
                nxt[i] = right

                if right != -1:
                    prev[right] = i

                nxt[j] = -1
                prev[j] = -1

                # Добавляем новые соседние пары.
                touch(left, True)
                touch(i, True)

            # Обновляем кучу только для изменившихся пар.
            for p in changed:
                version[p] += 1

                if positions[p]:
                    heapq.heappush(heap,
                                   (-len(positions[p]), min(positions[p]), version[p], p))

            if verbose and len(self.alph) % verbose_every == 0:
                print(f'\rСловарь: {len(self.alph)}/{self.vocab_size}', end='', flush=True)

        if verbose:
            print(f'\rСловарь: {len(self.alph)}/{self.vocab_size}')

        self.id2token = dict(enumerate(self.alph))
        self.token2id = {t: i for i, t in self.id2token.items()}

        # Индекс для ускорения.
        self._prefix = defaultdict(list)

        for token in self.alph:
            if token not in self.specials:
                self._prefix[token[0]].append(token)

        for char in self._prefix:
            self._prefix[char].sort(key=len, reverse=True)

        print('BPE fitted! Returned self.')
        
        return self

    def encode(self, text: str) -> list:
        encoded = []

        for part in self._split(text):
            if not part:
                continue

            if part in self.specials:
                encoded.append(self.token2id[part])
                continue

            i = 0

            while i < len(part):
                token = next((t for t in self._prefix.get(part[i], []) if part.startswith(t, i)), None)
                if token is None:
                    encoded.append(self.token2id[self.unk_token])
                    i += 1
                else:
                    encoded.append(self.token2id[token])
                    i += len(token)

        return encoded

    def decode(self, token_ids: list) -> str:
        return ''.join(self.id2token[i] for i in token_ids)
