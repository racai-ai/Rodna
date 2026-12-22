"""Lexicon-constrained Romanian orthographic normalization.
Non-standard Romanian is automatically converted in standard Romanian,
with "â" writing, and "sunt, suntem, sunteți" for "a fi" inflections.

Training input: iterable of canonical documents (strings), one document per item.
Use trusted standard (O1) documents, split by document before training/evaluation.
The reverse index is rebuilt from the supplied Lex instance, never mutating it.
"""

from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Dict, Set, List, Tuple, Optional, Iterable, Iterator
import math
import random
import re
import json
import unicodedata
from pathlib import Path

import torch
from torch import nn, Tensor
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence
from transformers import AutoModel, AutoTokenizer
from tqdm.auto import tqdm
from .lexicon import Lex
from .bert_model import dumitrescu_bert_v1
from . import _device
from ..config import ORTHO_MODEL_FOLDER, COROLA_FREQ_FILE
from .. import logger


WORD = re.compile(r'[^\W\d_]+(?:[\u0300-\u036f]+[^\W\d_]*)*', re.UNICODE)
# Protect URLs, emails and digit-containing identifiers before lexical matching.
TOKEN = re.compile(r'https?://\S+|www\.\S+|[^\s@]+@[^\s@]+|\w*\d\w*|' + WORD.pattern + r'|[^\s]', re.UNICODE)
OLD = {'sunt': 'sînt', 'suntem': 'sîntem', 'sunteți': 'sînteți'}
ROMANIAN_ALPHABET = 'aăâbcdefghiîjklmnopqrsștțuvwxyz'
CHARS: Dict[str, int] = {
    c: i + 2 for i, c in enumerate(
        sorted(ROMANIAN_ALPHABET + ROMANIAN_ALPHABET.upper())
    )
}


class Orthography(IntEnum):
    O1 = 0  # The standard Romanian writing with "â" and "sunt"
    O2 = 1  # The previous Romanian writing with "î" and "sînt"
    O3 = 2  # O1 with no diacritics
    O4 = 3  # O2 with no diacritics
# end class


Candidates = Dict[str, Set[Orthography]]
Probabilities = Dict[Orthography, float]


def clean(word: str) -> str:
    return unicodedata \
            .normalize('NFC', word) \
            .translate(str.maketrans('şţŞŢ', 'șțȘȚ'))


def transfer_case(source: str, target: str) -> str:
    if len(source) == len(target):
        return ''.join(t.upper() if s.isupper() else t.lower() for s, t in zip(source, target))
    # end if

    return target.upper() if source.isupper() else target.capitalize() if source.istitle() else target


def transform(word: str, orthography: Orthography) -> str:
    """Transforms an O1 word into the specified orthography."""
    result = word

    if orthography in (Orthography.O2, Orthography.O4):
        old = OLD.get(word.lower())

        if old is not None:
            result = transfer_case(word, old)
        else:
            result = word.replace('â', 'î').replace('Â', 'Î')
            result = result.replace('romîn', 'român')
            result = result.replace('Romîn', 'Român')
            result = result.replace('ROMÎN', 'ROMÂN')
        # end if
    # end if

    if orthography in (Orthography.O3, Orthography.O4):
        result = Lex._get_romanian_word_with_no_diacs(result)
    # end if

    return result
# end def


@dataclass(frozen=True)
class OrthographicReplacement:
    start: int
    end: int
    normalized_start: int
    normalized_end: int
    original: str
    normalized: str
    confidence: float


@dataclass
class OrthographyResult:
    original_text: str
    normalized_text: str
    orthography_probs: Probabilities
    replacements: List[OrthographicReplacement]

    @property
    def orthography(self) -> Orthography:
        return max(self.orthography_probs, key=self.orthography_probs.__getitem__)

    def original_offset(self, offset: int) -> int:
        """Map a normalized boundary to an original boundary; reject ambiguous interiors."""
        delta = 0

        for edit in self.replacements:
            if offset < edit.normalized_start:
                break
            # end if

            if offset == edit.normalized_start:
                return edit.start
            # end if

            if offset < edit.normalized_end:
                if len(edit.original) != len(edit.normalized):
                    raise ValueError('Boundary inside a length-changing replacement')
                # end if
                return edit.start + offset - edit.normalized_start
            # end if

            delta = edit.end - edit.normalized_end
        # end for

        return offset + delta

    def original_span(self, start: int, end: int) -> str:
        return self.original_text[self.original_offset(start):self.original_offset(end)]


@dataclass
class _Example:
    context: List[str]
    observed: List[str]
    candidates: List[Candidates]
    probs: Probabilities
    gold: Optional[List[str]] = None


class OrthographicRanker(nn.Module):
    def __init__(self, bert: nn.Module, chars: Dict[str, int]) -> None:
        super().__init__()

        self.bert = bert
        self.chars = chars
        self.embedding = nn.Embedding(len(chars) + 2, 64, padding_idx=0)
        self.char_lstm = nn.LSTM(64, 128, batch_first=True, bidirectional=True)
        self.scorer = nn.Sequential(
            nn.Linear(bert.config.hidden_size + 1025, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 1)
        )

    def encode_chars(self, words: List[str]) -> Tensor:
        rows = [torch.tensor([self.chars.get(c, 1) for c in w] or [1], dtype=torch.long) for w in words]
        lengths = torch.tensor([len(row) for row in rows])
        padded = pad_sequence(rows, batch_first=True).to(self.embedding.weight.device)
        packed = pack_padded_sequence(self.embedding(padded), lengths, batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.char_lstm(packed)

        return torch.cat((hidden[-2], hidden[-1]), dim=-1)

    def forward(self, inputs: Dict[str, Tensor], pooling: Tensor, observed: List[str],
                candidates: List[str], owners: Tensor, slots: Tensor, priors: Tensor, log_freq: Tensor,
                width: int, prior_weight: float) -> Tensor:
        states = self.bert(**inputs).last_hidden_state
        # Pool BERT wordpieces for ambiguous positions only.
        h = pooling.to(states.dtype) @ states.flatten(0, 1)
        e = self.encode_chars(observed + candidates)
        ex = e[:len(observed)][owners]
        ew = e[len(observed):]
        features = torch.cat((h[owners], ex, ew, (ex - ew).abs(), ex * ew, log_freq[:, None].to(ex.dtype)), dim=-1)
        scores = self.scorer(features).squeeze(-1).float() + prior_weight * priors.clamp_min(1e-8).log()
        logits = scores.new_full((len(observed), width), float('-inf'))

        return logits.index_put((owners, slots), scores)


class RoOrthography:
    def __init__(self, lex: Lex,
                 *,
                 prior_weight: float = 1.0,
                 o1_threshold: float = 0.95,
                 max_words: int = 96,
                 # If the total frequency of the candidates
                 # of a word is less than this, include all candidates.
                 min_total: int = 1000,
                 # If the frequency of a candidate multiplied by this
                 # is less than the total frequency of the candidates,
                 # the candidate is excluded.
                 min_share: float = 2e-4,
                 # The min frequency of candidate words.
                 # Below this the candidate is excluded.
                 max_rare: int = 10) -> None:
        self.lex = lex

        if min_total < 1 or max_rare < 0 or not 0 <= min_share < 1:
            raise ValueError('Invalid frequency thresholds')
        # end if

        self.min_total = min_total
        self.min_share = min_share
        self.max_rare = max_rare

        self._read_frequency_file(frequency_file=Path(COROLA_FREQ_FILE))

        self.device = _device
        self.prior_weight = prior_weight
        self.o1_threshold = o1_threshold
        self.max_words = max_words
        self.reverse_index: Dict[str, Candidates] = {}
        self.model: Optional[OrthographicRanker] = None
        self.tokenizer = None
        # Historical forms of fi are never canonical targets. Additional exceptions
        # can be supplied after auditing the actual lexicon.
        excluded = set(OLD.values())

        for word in tqdm(lex.get_lemma_lexicon(), desc='Reverse index', unit='wd'):
            if not word.isalpha() or word.lower() in excluded:
                continue
            # end if

            for orth in Orthography:
                variant = transform(word, orth)
                self.reverse_index.setdefault(
                    variant, {}).setdefault(word, set()).add(orth)
            # end for
        # end for

        self.chars = CHARS

    def _read_frequency_file(self, frequency_file: Path) -> None:
        self.freq: Dict[str, int] = {}
        line_count = 0

        with frequency_file.open(encoding='utf-8') as stream:
            for n, line in enumerate(stream, 1):
                line_count += 1

                if line_count % 100000 == 0:
                    logger.info(f'Read [{line_count}] lines from file [{frequency_file.name}]')
                # end if
                
                if not line.strip():
                    continue
                # end if

                word, sep, count = line.rstrip('\r\n').partition('\t')

                if not sep or not word or not count.isdecimal():
                    logger.warning(
                        f'{frequency_file}:{n}: expected word TAB count'
                    )
                # end if

                word = clean(word)

                if word.isalpha():
                    self.freq[word] = self.freq.get(word, 0) + int(count)
                # end if
            # end for
        # end with

        if not any(self.freq.values()):
            raise ValueError('No positive O1 word counts')
        # end if

    def get_canonical_candidates(self, word: str) -> Candidates:
        word = clean(word)
        result: Candidates = {}

        if not WORD.fullmatch(word):
            return result
        # end if

        for key in {word, word.lower()}:
            for candidate, orths in self.reverse_index.get(key, {}).items():
                restored = transfer_case(word, candidate)
                result.setdefault(restored, set()).update(orths)
            # end for
        # end for

        if len(result) < 2:
            return result
        # end if

        counts = {w: self.freq.get(w, 0) for w in result}
        total = sum(counts.values())
        ordered = sorted(result, key=lambda w: (-counts[w], w))

        if total < self.min_total:
            # If total is too less, return everything.
            return {w: result[w] for w in ordered}
        # end if

        filtered_result = {
            w: result[w] for w in ordered
            if (
                # Require both not be rare AND be a significant
                # share from the full total
                counts[w] >= self.max_rare and
                counts[w] >= self.min_share * total
            )
        }

        if not filtered_result:
            # Rare terms, return them all as well.
            return {w: result[w] for w in ordered}
        else:
            return filtered_result
        # end if
    # end def

    def lexical_probs(self, choices: List[str]) -> Dict[str, float]:
        """Compute Laplace-smoothed O1 candidate probabilities."""
        weights = {w: self.freq.get(w, 0) + 1 for w in choices}
        total = sum(weights.values())

        return {w: value / total for w, value in weights.items()}
    # end def

    def detect_document_orthography(self, text: str) -> Probabilities:
        """Tempered composite likelihood with uniform prior and 5% noise floor.

        Each distinct informative spelling votes once. Unknown and orthographically
        invariant forms supply no evidence. Scores are heuristic, not calibrated.
        """
        scores = [0.0] * 4
        seen: Set[str] = set()
        count = 0

        for match in TOKEN.finditer(text):
            word = clean(match.group())

            if word in seen:
                continue
            # end if

            seen.add(word)
            candidates = self.get_canonical_candidates(word)
            compatible = set().union(*candidates.values()) if candidates else set()

            if not compatible or len(compatible) == 4:
                continue
            # end if

            count += 1

            for orth in Orthography:
                scores[orth] += math.log(0.95 if orth in compatible else 0.05)
            # end for
        # end for

        scale = max(1.0, math.sqrt(count))
        weights = [math.exp((s - max(scores)) / scale) for s in scores]

        return {orth: weights[orth] / sum(weights) for orth in Orthography}

    def _prepare(self, words: List[str], probs: Probabilities,
                 gold: Optional[List[str]] = None) -> _Example:
        candidates = [self.get_canonical_candidates(w) for w in words]
        # First pass: insert ALL globally unambiguous canonical forms before BERT.
        context = [next(iter(c)) if len(c) == 1 else w for w, c in zip(words, candidates)]

        return _Example(context, words, candidates, probs, gold)

    def _initialize(self) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(dumitrescu_bert_v1, use_fast=True)
        self.model = OrthographicRanker(AutoModel.from_pretrained(
            dumitrescu_bert_v1), self.chars).to(self.device)

    def _windows(self, words: List[str], probs: Probabilities,
                 gold: Optional[List[str]] = None) -> Iterator[Tuple[int, _Example]]:
        # Split at sentence punctuation or a bounded word count. Check actual
        # wordpiece length too; never silently truncate an ambiguous position.
        start = 0

        while start < len(words):
            end = min(start + self.max_words, len(words))

            for i in range(start, end):
                if words[i] in ('.', '!', '?', '…'):
                    end = i + 1
                    break
                # end if
            # end for

            ex = self._prepare(words[start:end], probs, None if gold is None else gold[start:end])

            if self.tokenizer is not None:
                limit = min(512, self.model.bert.config.max_position_embeddings)

                while len(self.tokenizer(ex.context, is_split_into_words=True)['input_ids']) > limit and end > start + 1:
                    end = start + max(1, (end - start) // 2)
                    ex = self._prepare(words[start:end], probs, None if gold is None else gold[start:end])
                # end while
            # end if

            yield start, ex
            start = end
        # end while

    def _batch(self, examples: List[_Example],
               training: bool = False) -> Tuple[Optional[Tensor], List[Tuple[int, int, List[str]]], Tensor]:
        positions: List[Tuple[int, int, List[str]]] = []
        observed: List[str] = []
        flat: List[str] = []
        owners: List[int] = []
        slots: List[int] = []
        priors: List[float] = []
        log_freq: List[float] = []
        labels: List[int] = []
        encoded = self.tokenizer([ex.context for ex in examples], is_split_into_words=True, padding=True, return_tensors='pt')
        length = encoded['input_ids'].shape[1]
        pieces: List[List[int]] = []

        for b, ex in enumerate(examples):
            ids = encoded.word_ids(batch_index=b)
            mapping: Dict[int, List[int]] = {}

            for j, idx in enumerate(ids):
                if idx is not None:
                    mapping.setdefault(idx, []).append(b * length + j)
                # end if
            # end for

            for i, options in enumerate(ex.candidates):
                if len(options) < 2 or i not in mapping:
                    continue
                # end if

                choices = list(options)
                q = self.lexical_probs(choices)

                if training and (ex.gold is None or ex.gold[i] not in options):
                    continue
                # end if

                owner = len(observed)
                positions.append((b, i, choices))
                pieces.append(mapping[i])
                observed.append(ex.observed[i])
                labels.append(choices.index(ex.gold[i]) if training else -1)

                for j, candidate in enumerate(choices):
                    flat.append(candidate)
                    log_freq.append(math.log(q[candidate]))
                    owners.append(owner)
                    slots.append(j)
                    priors.append(sum(ex.probs[o] for o in options[candidate]))
                # end for
            # end for
        # end for

        targets = torch.tensor(labels, dtype=torch.long, device=self.device)

        if not positions:
            return None, positions, targets
        # end if

        pooling = torch.zeros((len(positions), len(examples) * length), device=self.device)

        for row, indices in enumerate(pieces):
            pooling[row, indices] = 1.0 / len(indices)
        # end for

        inputs = {k: v.to(self.device) for k, v in encoded.items()}
        logits = self.model(
            inputs, pooling, observed, flat,
            torch.tensor(owners, device=self.device),
            torch.tensor(slots, device=self.device),
            torch.tensor(priors, device=self.device),
            torch.tensor(log_freq, device=self.device),
            max(len(p[2]) for p in positions),
            self.prior_weight
        )
        
        return logits, positions, targets

    def normalize(self, text: str, batch_size: int = 16, force: bool = False) -> OrthographyResult:
        probs = self.detect_document_orthography(text)

        if not force and probs[Orthography.O1] >= self.o1_threshold:
            return OrthographyResult(text, text, probs, [])
        # end if

        matches = list(TOKEN.finditer(text))
        words = [m.group() for m in matches]
        prepared = self._prepare(words, probs)
        output = prepared.context.copy()
        confidence = [1.0] * len(words)

        if any(len(c) > 1 for c in prepared.candidates):
            if self.model is None:
                raise RuntimeError('Load or train an orthographic ranker before normalizing ambiguous words')
            # end if

            self.model.eval()
            pending: List[Tuple[int, _Example]] = []

            def resolve(batch: List[Tuple[int, _Example]]) -> None:
                with torch.inference_mode():
                    logits, positions, _ = self._batch([ex for _, ex in batch])

                    if logits is None:
                        return
                    # end if
                    values, indices = logits.softmax(-1).max(-1)

                    for (b, i, choices), value, index in zip(positions, values.tolist(), indices.tolist()):
                        pos = batch[b][0] + i
                        output[pos] = choices[index]
                        confidence[pos] = value
                    # end for
                # end with
            # end def

            for start, ex in self._windows(words, probs):
                if not any(len(c) > 1 for c in ex.candidates):
                    continue
                # end if

                pending.append((start, ex))

                if len(pending) >= batch_size:
                    resolve(pending)
                    pending.clear()
                # end if
            # end for

            if pending:
                resolve(pending)
            # end if
        # end if

        parts: List[str] = []
        replacements: List[OrthographicReplacement] = []
        cursor = 0
        delta = 0

        for match, word, conf in zip(matches, output, confidence):
            start, end = match.span()
            parts.extend([text[cursor:start], word])

            if word != match.group():
                replacements.append(OrthographicReplacement(start, end, start + delta, start + delta + len(word), match.group(), word, conf))
                delta += len(word) - (end - start)
            # end if

            cursor = end
        # end for

        parts.append(text[cursor:])
        return OrthographyResult(text, ''.join(parts), probs, replacements)

    def train(self, train_file: Path, dev_file: Path,
              document_words: int = 150,
              epochs: int = 15, batch_size: int = 8,
              bert_lr: float = 2e-5, head_lr: float = 1e-3,
              seed: int = 1234, patience: Optional[int] = 2) -> List[float]:
        """Train the orthographic normalizer from UTF-8 sentence files.

        Each input file contains one sentence per line, in O1 orthography.
        Consecutive sentences are grouped into documents containing at least
        document_words words, except possibly the last document.
        Sentence boundaries and original punctuation are preserved.
        """

        if document_words < 1:
            raise ValueError('document_words must be positive')
        # end if

        def read_documents(file_path: Path) -> List[str]:
            documents: List[str] = []
            sentences: List[str] = []
            word_count = 0
            total_words = 0
            total_sentences = 0

            with Path(file_path).open('r', encoding='utf-8') as f:
                for line in f:
                    sentence = line.strip()

                    if not sentence:
                        continue
                    # end if

                    count = len(WORD.findall(sentence))
                    sentences.append(sentence)
                    word_count += count
                    total_words += count
                    total_sentences += 1

                    if word_count >= document_words:
                        documents.append(' '.join(sentences))
                        sentences.clear()
                        word_count = 0
                    # end if
                # end for
            # end with

            # Keep the remaining sentences in the last document.
            if sentences:
                documents.append(' '.join(sentences))
            # end if

            if not total_words:
                raise ValueError(f'No words found in {file_path}')
            # end if

            logger.info(
                f'{file_path.name}: {total_words:,} words, '
                f'{total_sentences:,} sentences, '
                f'{len(documents):,} documents, '
                f'{total_words / len(documents):.2f} words/document'
            )

            return documents
        # end def

        train_documents = read_documents(train_file)
        dev_documents = read_documents(dev_file)

        # Load BERT model to fine-tune
        self._initialize()

        return self._fit(
            documents=train_documents,
            dev_documents=dev_documents,
            epochs=epochs,
            batch_size=batch_size,
            bert_lr=bert_lr,
            head_lr=head_lr,
            seed=seed,
            patience=patience
        )
    # end def

    def _fit(self, documents: Iterable[str], dev_documents: Iterable[str],
            epochs: int, batch_size: int,
            bert_lr: float, head_lr: float,
            seed: int,
            patience: Optional[int]) -> List[float]:
        """Return token-weighted training losses for the completed epochs.

        Supply disjoint, canonical O1 corpora in stable order. Development uses
        all four orthographies for each document. Accuracy covers ambiguous
        positions with a gold candidate, grouped by the applied transformation.
        Save and restore the highest overall development token accuracy.
        Patience counts consecutive epochs without improvement (None disables stopping). Without development
        data, save each epoch and keep the last model as before.
        """

        if epochs < 1 or batch_size < 1 or (patience is not None and patience < 1):
            raise ValueError('Use positive epochs, batch_size and patience, or patience=None')
        # end if

        if dev_documents is documents:
            raise ValueError('Use separate training and development corpora')
        # end if

        for corpus in (documents, dev_documents):
            if epochs > 1 and iter(corpus) is corpus:
                raise ValueError('Both corpora must be reiterable for multiple epochs')
            # end if
        # end for

        torch.manual_seed(seed)
        rng = random.Random(seed)
        orthographies = list(Orthography)

        if self.model is None:
            self._initialize()
        # end if

        for param in self.model.parameters():
            param.requires_grad_(True)
        # end for

        head = [p for name, p in self.model.named_parameters() if not name.startswith('bert.')]
        optimizer = torch.optim.AdamW([
            {
                'params': self.model.bert.parameters(),
                'lr': bert_lr
            },
            {
                'params': head,
                'lr': head_lr
            }
        ])
        history: List[float] = []
        best_accuracy = -math.inf
        best_epoch = 0

        def batches(corpus: Iterable[str], training: bool) -> Iterator[List[Tuple[_Example, List[Orthography]]]]:
            pending: List[Tuple[_Example, List[Orthography]]] = []

            for document in corpus:
                gold = [clean(m.group()) for m in TOKEN.finditer(document)]
                known = [word in self.get_canonical_candidates(word) for word in gold]
                variants = rng.choices(orthographies, weights=[0.1, 0.2, 0.35, 0.35]) if training else orthographies

                for orth in variants:
                    words: List[str] = []
                    sources: List[Orthography] = []

                    for word, in_lexicon in zip(gold, known):
                        words.append(transform(word, orth)
                                     if in_lexicon else word)
                        sources.append(orth
                                       if in_lexicon else Orthography.O1)
                    # end for

                    probs = self.detect_document_orthography(' '.join(words))

                    for start, ex in self._windows(words, probs, gold):
                        if not any(len(c) > 1 and g in c for c, g in zip(ex.candidates, ex.gold)):
                            continue
                        # end if

                        pending.append((ex, sources[start:start + len(ex.observed)]))

                        if len(pending) == batch_size:
                            yield pending
                            pending = []
                        # end if
                    # end for
                # end for
            # end for

            if pending:
                yield pending
            # end if
        # end def

        def run_epoch(corpus: Iterable[str], training: bool, epoch: int) -> Tuple[float, float]:
            phase = 'train' if training else 'dev'
            self.model.train(training)
            total = 0.0
            count = 0
            correct = dict.fromkeys(orthographies, 0)
            counts = dict.fromkeys(orthographies, 0)
            label = f'Epoch {epoch}/{epochs} {phase}'

            with torch.set_grad_enabled(training), tqdm(
                batches(corpus, training), desc=label, unit='batch', leave=False
            ) as progress:
                for batch in progress:
                    if training:
                        optimizer.zero_grad(set_to_none=True)
                    # end if

                    # training=True requests gold labels even during evaluation.
                    logits, positions, targets = self._batch([ex for ex, _ in batch], training=True)

                    if logits is None:
                        continue
                    # end if

                    loss = F.cross_entropy(logits, targets)
                    value = loss.item()

                    if not math.isfinite(value):
                        raise FloatingPointError(f'{label} produced non-finite loss')
                    # end if

                    if training:
                        loss.backward()
                        nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                        optimizer.step()
                    # end if

                    total += value * targets.numel()
                    count += targets.numel()
                    hits = logits.detach().argmax(dim=1).eq(targets).tolist()

                    for (b, i, _), hit in zip(positions, hits):
                        source = batch[b][1][i]
                        counts[source] += 1
                        correct[source] += int(hit)
                    # end for

                    progress.set_postfix(loss=f'{total / count:.5f}', tokens=count, refresh=False)
                # end for
            # end with

            if not count:
                raise ValueError(f'No supervised ambiguous tokens in {label}')
            # end if

            accuracy = ' '.join(
                f'{o.name}={correct[o] / counts[o]:.2%} ({correct[o]}/{counts[o]})'
                if counts[o] else f'{o.name}=N/A (0)'
                for o in orthographies
            )

            tqdm.write(f'{label} loss={total / count:.6f} accuracy {accuracy}')

            return total / count, sum(correct.values()) / count
        # end def

        for epoch in range(1, epochs + 1):
            train_loss, _ = run_epoch(documents, True, epoch)
            history.append(train_loss)

            if dev_documents is None:
                self.save()
                continue
            # end if

            _, dev_accuracy = run_epoch(dev_documents, False, epoch)

            if dev_accuracy > best_accuracy:
                self.save()
                best_accuracy = dev_accuracy
                best_epoch = epoch
                tqdm.write(f'Saved best checkpoint at epoch {epoch} (dev accuracy={best_accuracy:.2%})')
            elif patience is not None and epoch - best_epoch >= patience:
                tqdm.write(f'Early stopping at epoch {epoch}, best epoch was {best_epoch}')
                break
            # end if
        # end for

        if dev_documents is not None and best_epoch != epoch:
            del optimizer, head
            self.load()
        # end if

        self.model.eval()
        return history
    # end def

    def save(self) -> None:
        if self.model is None:
            raise RuntimeError('No model to save')
        # end if

        folder = Path(ORTHO_MODEL_FOLDER)
        self.model.bert.save_pretrained(folder / 'bert')
        self.tokenizer.save_pretrained(folder / 'bert')
        head = {k: v.detach().cpu() for k, v in self.model.state_dict().items() if not k.startswith('bert.')}
        torch.save(head, folder / 'ranker.pt')
        config = {
            'version': 2,
            'min_total': self.min_total,
            'min_share': self.min_share,
            'max_rare': self.max_rare,
            'model_id': dumitrescu_bert_v1,
            'chars': self.model.chars,
            'prior_weight': self.prior_weight,
            'o1_threshold': self.o1_threshold,
            'max_words': self.max_words
        }

        (folder / 'orthography.json').write_text(json.dumps(config, ensure_ascii=False, indent=4), encoding='utf-8')

    def load(self) -> None:
        folder = Path(ORTHO_MODEL_FOLDER)
        config = json.loads((folder / 'orthography.json').read_text(encoding='utf-8'))

        if config['version'] != 2 or config['model_id'] != dumitrescu_bert_v1:
            raise ValueError('Incompatible orthographic model checkpoint')
        # end if

        self.min_total = config['min_total']
        self.min_share = config['min_share']
        self.max_rare = config['max_rare']
        self.chars = config['chars']
        self.prior_weight = config['prior_weight']
        self.o1_threshold = config['o1_threshold']
        self.max_words = config['max_words']
        self.tokenizer = AutoTokenizer.from_pretrained(folder / 'bert', use_fast=True)
        self.model = OrthographicRanker(AutoModel.from_pretrained(folder / 'bert'), self.chars)
        head = torch.load(folder / 'ranker.pt', map_location=_device, weights_only=True)
        missing, unexpected = self.model.load_state_dict(head, strict=False)

        if unexpected or any(not key.startswith('bert.') for key in missing):
            raise ValueError('Incomplete or incompatible scoring head')
        # end if

        self.model.to(self.device).eval()


if __name__ == '__main__':
    # Use this module to train the orthograpnic normalizer.
    lexicon = Lex()
    ortho = RoOrthography(lex=lexicon)
    corola_rrt_train_file = Path('data') / Path('training') / \
        Path('orthography') / Path('corola-splitter-and-rrt-train.txt')
    rrt_dev_file = Path('data') / Path('training') / \
        Path('orthography') / Path('rrt-dev.txt')
    ortho.train(train_file=corola_rrt_train_file, dev_file=rrt_dev_file)
