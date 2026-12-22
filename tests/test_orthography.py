from typing import Set
import json
from typing import Dict, List, Any, Tuple
from pathlib import Path
from . import lexicon, RoOrthography, Orthography, trained_ortho
import pytest
from copy import copy

# Test RoOrthography for methods that do not require training
bare_ortho = RoOrthography(lex=lexicon, max_words=4)


@pytest.mark.parametrize(
    'word, expected, excluded',
    [
        ('rau', {'râu', 'rău'}, {'rau'}),
        ('gind', {'gând'}, set()),
        ('sint', {'sunt'}, set()),
        ('sînt', {'sunt'}, {'sînt'}),
        ('sîntem', {'suntem'}, {'sîntem'}),
        ('sînteți', {'sunteți'}, {'sînteți'}),
        # If you want to include 'fătă', 'fâță' and 'fâța',
        # which are infrequent, you have to set RoOrthography min_share=1e-6
        ('fata', {
            'fata', 'fată', 'fața', 'față' 
        }, set()),
        ('Romania', {'România'}, set()),
        ('romanesc', {'românesc'}, set()),
        ('Gind', {'Gând'}, set()),
        ('GIND', {'GÂND'}, set()),
        ('RAU', {'RÂU', 'RĂU'}, set())
    ]
)
def test_canonical_candidates(
    word: str,
    expected: Set[str],
    excluded: Set[str]
) -> None:
    candidates = set(bare_ortho.get_canonical_candidates(word))

    assert expected <= candidates
    assert excluded.isdisjoint(candidates)
# end def


@pytest.mark.parametrize(
    'word',
    [
        '',
        '12345',
        '?!',
        'abc123',
        'https://www.racai.ro',
        'xqzwkplm'
    ]
)
def test_no_canonical_candidates(word: str) -> None:
    assert not bare_ortho.get_canonical_candidates(word)
# end def


@pytest.mark.parametrize(
    'word, candidate, expected',
    [
        ('râu', 'râu', {Orthography.O1}),
        ('rîu', 'râu', {Orthography.O2}),
        ('rau', 'râu', {Orthography.O3}),
        ('riu', 'râu', {Orthography.O4}),
        ('rau', 'rău', {Orthography.O3, Orthography.O4}),
        ('sunt', 'sunt', {Orthography.O1, Orthography.O3}),
        ('sînt', 'sunt', {Orthography.O2}),
        ('sint', 'sunt', {Orthography.O4}),
        ('român', 'român', {Orthography.O1, Orthography.O2}),
        ('roman', 'român', {Orthography.O3, Orthography.O4}),
        ('fata', 'fată', {Orthography.O3, Orthography.O4}),
        ('fata', 'față', {Orthography.O3, Orthography.O4}),
        ('fata', 'fața', {Orthography.O3, Orthography.O4}),
        ('fata', 'fata', set(Orthography))
    ]
)
def test_candidate_orthographies(
    word: str,
    candidate: str,
    expected: Set[Orthography]
) -> None:
    candidates = bare_ortho.get_canonical_candidates(word)

    assert candidate in candidates
    assert candidates[candidate] == expected
# end def


def test_document_orthography_detection():
    cases_file = Path(__file__).resolve().parent / \
        Path('data') / Path('ro_orthography_cases.json')

    cases: List[Dict[str, str]] = json.loads(
        cases_file.read_text(encoding='utf-8')
    )

    for case in cases:
        probs = bare_ortho.detect_document_orthography(case['text'])
        predicted = max(probs, key=probs.__getitem__)

        assert predicted == Orthography[case['expected']], \
            f"{case['id']}: predicted {predicted.name}, {probs}"
    # end for


def test_prepare() -> None:
    """Prepares input tokens for the BERT orthographic normalizer.
    Should only insert unambiguous forms into the input sentence for BERT!"""

    words = ['Gind', 'rau', '.', 'xqzwkplm']
    probs = {orth: float(orth == Orthography.O4) for orth in Orthography}
    gold = ['Gând', 'rău', '.', 'xqzwkplm']

    example = bare_ortho._prepare(words.copy(), probs, gold.copy())

    # Original tokens must remain unchanged.
    assert example.observed == words

    # Only globally unambiguous forms are normalized before BERT.
    assert example.context == ['Gând', 'rau', '.', 'xqzwkplm']

    # Document probabilities and gold annotations are preserved.
    assert example.probs == probs
    assert example.gold == gold

    # Unambiguous candidate.
    assert set(example.candidates[0]) == {'Gând'}

    # Ambiguous candidates retain their source orthographies.
    assert example.candidates[1]['râu'] == {Orthography.O3}
    assert example.candidates[1]['rău'] == {Orthography.O3, Orthography.O4}

    # Punctuation and unknown words have no candidates.
    assert example.candidates[2:] == [{}, {}]

    # Inference must produce the same context without gold annotations.
    inference = bare_ortho._prepare(words.copy(), probs)

    assert inference.gold is None
    assert inference.context == example.context
# end def


def test_windows() -> None:
    words = [
        'Gind', 'rau', '.',
        'Sint', 'acasa', '!',
        'Unde', 'sint', '?',
        'Poate', 'miine', '…',
        'Un', 'doi', 'trei', 'patru', 'cinci', 'sase'
    ]

    gold = [
        'Gând', 'rău', '.',
        'Sunt', 'acasă', '!',
        'Unde', 'sunt', '?',
        'Poate', 'mâine', '…',
        'Un', 'doi', 'trei', 'patru', 'cinci', 'șase'
    ]

    probs = {orth: float(orth == Orthography.O4) for orth in Orthography}
    windows = list(bare_ortho._windows(words, probs, gold))

    # Four sentences and two windows for the final fragment.
    assert len(windows) == 6

    # Absolute token offsets.
    assert [start for start, _ in windows] == [0, 3, 6, 9, 12, 16]

    # Window lengths.
    assert [len(ex.observed) for _, ex in windows] == [3, 3, 3, 3, 4, 2]

    # Check token and gold alignment.
    for start, ex in windows:
        end = start + len(ex.observed)

        assert ex.observed == words[start:end]
        assert ex.gold == gold[start:end]
        assert ex.probs == probs
        assert len(ex.context) == len(ex.observed)
        assert len(ex.candidates) == len(ex.observed)
        assert len(ex.observed) <= bare_ortho.max_words
    # end for

    # No missing or duplicated tokens.
    assert [w for _, ex in windows for w in ex.observed] == words

    # Empty input.
    assert list(bare_ortho._windows([], probs)) == []

    # Inference without gold annotations.
    inference = list(bare_ortho._windows(words, probs))

    assert len(inference) == len(windows)
    assert all(ex.gold is None for _, ex in inference)


def test_batch() -> None:
    import math
    import torch

    # Share the read-only lexicon and index, but keep the model local.
    ortho = copy(bare_ortho)
    ortho.device = torch.device('cpu')

    with torch.random.fork_rng(devices=[]):
        ortho._initialize()
    # end with

    assert ortho.tokenizer.is_fast
    assert ortho.model is not None

    ortho.model.eval()

    assert all(p.device.type == 'cpu' for p in ortho.model.parameters())

    o1, o2, o3, o4 = Orthography
    probs = {o1: 0.1, o2: 0.2, o3: 0.3, o4: 0.4}

    first = ortho._prepare(
        ['Gind', 'rau', '.'], probs, ['Gând', 'rău', '.']
    )
    second = ortho._prepare(['fata'], probs, ['fata'])
    third = ortho._prepare(['paturilor'], probs, ['păturilor'])
    examples = [first, second, third]

    # Observe the real ranker's inputs without changing its forward pass.
    calls: List[Tuple[Any, ...]] = []

    def capture(module: torch.nn.Module, args: Tuple[Any, ...]) -> None:
        calls.append(args)
    # end def

    with ortho.model.register_forward_pre_hook(capture), torch.no_grad():
        logits, positions, targets = ortho._batch(examples, training=True)
    # end with

    assert len(calls) == 1
    assert len(calls[0]) == 10

    (
        inputs, pooling, observed, flat, owners,
        slots, priors, log_freq, width, weight
    ) = calls[0]

    # Check the ambiguous words selected for ranking.
    assert observed == ['rau', 'fata', 'paturilor']
    assert {'rău', 'râu'} <= first.candidates[1].keys()
    assert {'fata', 'fața'} <= second.candidates[0].keys()
    assert {'paturilor', 'păturilor'} <= third.candidates[0].keys()

    options = [
        first.candidates[1],
        second.candidates[0],
        third.candidates[0]
    ]

    # Preserve the frequency-based candidate ordering.
    choices = [list(c) for c in options]

    # Independently verify decreasing frequency ordering,
    # with lexicographical ordering for equal frequencies.
    for group in choices:
        expected_order = sorted(
            group,
            key=lambda w: (-ortho.freq.get(w, 0), w)
        )
        assert group == expected_order
    # end for

    # Check batch indices, word indices and candidate ordering.
    assert positions == [
        (0, 1, choices[0]),
        (1, 0, choices[1]),
        (2, 0, choices[2])
    ]

    # Check the gold candidate indices.
    assert targets.tolist() == [
        choices[0].index('rău'),
        choices[1].index('fata'),
        choices[2].index('păturilor')
    ]

    assert targets.dtype == torch.long
    assert targets.device.type == 'cpu'
    assert targets.shape == (3,)

    # Check the flattened candidate representation.
    assert flat == [
        word for group in choices for word in group
    ]

    assert owners.tolist() == [
        i for i, group in enumerate(choices) for _ in group
    ]

    assert slots.tolist() == [
        j for group in choices for j in range(len(group))
    ]

    assert owners.dtype == torch.long
    assert slots.dtype == torch.long
    assert owners.device.type == 'cpu'
    assert slots.device.type == 'cpu'

    assert width == max(map(len, choices))
    assert weight == ortho.prior_weight

    # Check the orthographic priors.
    assert priors.shape == (len(flat),)
    assert priors.device.type == 'cpu'
    assert torch.isfinite(priors).all()
    assert (priors > 0.0).all()
    assert (priors <= 1.0).all()

    for k, (owner, word) in enumerate(zip(owners.tolist(), flat)):
        compatible = options[owner][word]
        expected_prior = sum(
            p for o, p in probs.items() if o in compatible
        )

        assert priors[k].item() == pytest.approx(expected_prior)
    # end for

    # Check the lexical log-probabilities.
    assert log_freq.ndim == 1
    assert log_freq.shape == priors.shape
    assert log_freq.device.type == 'cpu'
    assert torch.isfinite(log_freq).all()
    assert (log_freq <= 0.0).all()

    # Independently compute Laplace-smoothed probabilities.
    offset = 0

    for group in choices:
        total = sum(ortho.freq.get(w, 0) + 1 for w in group)
        size = len(group)
        group_log_freq = log_freq[offset:offset + size]

        for j, word in enumerate(group):
            count = ortho.freq.get(word, 0)
            expected_log_freq = math.log((count + 1) / total)

            assert group_log_freq[j].item() == pytest.approx(
                expected_log_freq, abs=1e-6
            )
        # end for

        # Lexical probabilities must sum to one per ambiguous word.
        assert group_log_freq.exp().sum().item() == pytest.approx(
            1.0, abs=1e-6
        )

        offset += size
    # end for

    assert offset == len(flat)

    # Check that unambiguous forms have been normalized before BERT.
    assert first.context == ['Gând', 'rau', '.']
    assert second.context == ['fata']
    assert third.context == ['paturilor']

    # Use the tokenizer's word spans to check pooling
    # independently of word_ids().
    encoded = ortho.tokenizer(
        [['Gând', 'rau', '.'], ['fata'], ['paturilor']],
        is_split_into_words=True,
        padding=True,
        return_tensors='pt'
    )

    torch.testing.assert_close(inputs, dict(encoded))

    length = encoded['input_ids'].shape[1]
    expected = torch.zeros(len(positions), len(examples), length)

    assert (encoded['attention_mask'] == 0).any()

    for row, (batch, index, _) in enumerate(positions):
        span = encoded.word_to_tokens(batch, index)

        assert span is not None

        count = span.end - span.start

        assert count > 0

        expected[row, batch, span.start:span.end] = 1.0 / count
    # end for

    # Ensure that pooling is tested on a multi-piece word.
    assert expected[2].count_nonzero() > 1

    torch.testing.assert_close(pooling, expected.flatten(1))

    # Each pooling row must sum to one.
    torch.testing.assert_close(
        pooling.sum(dim=1),
        torch.ones(len(positions))
    )

    # Check the ranker's output.
    assert logits is not None
    assert logits.device.type == 'cpu'
    assert logits.shape == (len(positions), width)
    assert min(map(len, choices)) < width

    probabilities = logits.softmax(dim=-1)

    for row, group in enumerate(choices):
        size = len(group)

        # Valid candidates must have finite scores.
        assert torch.isfinite(logits[row, :size]).all()

        # Padding must have negative infinity scores.
        assert torch.isneginf(logits[row, size:]).all()

        # Padding must receive zero probability.
        assert (probabilities[row, size:] == 0.0).all()

        # Valid candidate probabilities must sum to one.
        assert probabilities[row, :size].sum().item() == pytest.approx(
            1.0, abs=1e-6
        )
    # end for

    # Training excludes missing and invalid labels.
    # Inference ignores gold labels.
    first.gold = None
    second.gold = ['absent']
    third.gold = None

    with torch.no_grad():
        empty, skipped, labels = ortho._batch(
            examples, training=True
        )
        scores, retained, labels_infer = ortho._batch(examples)
    # end with

    assert empty is None
    assert skipped == []
    assert labels.numel() == 0
    assert labels.dtype == torch.long

    assert scores is not None
    assert retained == positions
    assert labels_infer.tolist() == [-1, -1, -1]

    # The model is in evaluation mode, so removing gold labels
    # must leave the computed scores unchanged.
    torch.testing.assert_close(scores, logits)
# end def


NORMALIZATION_CASES: List[Tuple[str, str, str, str]] = [
    (
        'Fata își spală fața în fiecare dimineață înainte de a merge la școală.',
        'Fata își spală fața în fiecare dimineață înainte de a merge la școală.',
        'Fata isi spala fata in fiecare dimineata inainte de a merge la scoala.',
        'Fata isi spala fata in fiecare dimineata inainte de a merge la scoala.'
    ),
    (
        'Îmi pare rău că am aruncat mingea în râul care curge lângă casă.',
        'Îmi pare rău că am aruncat mingea în rîul care curge lîngă casă.',
        'Imi pare rau ca am aruncat mingea in raul care curge langa casa.',
        'Imi pare rau ca am aruncat mingea in riul care curge linga casa.'
    ),
    (
        'Noi suntem români și suntem mândri că vorbim limba română.',
        'Noi sîntem români și sîntem mîndri că vorbim limba română.',
        'Noi suntem romani si suntem mandri ca vorbim limba romana.',
        'Noi sintem romani si sintem mindri ca vorbim limba romana.'
    ),
    (
        'Când sunt acasă, mama sa îl roagă să cumpere pâine și lapte.',
        'Cînd sînt acasă, mama sa îl roagă să cumpere pîine și lapte.',
        'Cand sunt acasa, mama sa il roaga sa cumpere paine si lapte.',
        'Cind sint acasa, mama sa il roaga sa cumpere piine si lapte.'
    ),
    (
        'Sunteți siguri că mâine dimineață vom găsi un loc de mâncare în oraș?',
        'Sînteți siguri că mîine dimineață vom găsi un loc de mîncare în oraș?',
        'Sunteti siguri ca maine dimineata vom gasi un loc de mancare in oras?',
        'Sinteti siguri ca miine dimineata vom gasi un loc de mincare in oras?'
    )
]


@pytest.mark.parametrize(
    'orthography',
    list(Orthography),
    ids=[o.name for o in Orthography]
)
@pytest.mark.parametrize(
    'sentences',
    NORMALIZATION_CASES,
    ids=[
        'fata-fata',
        'rau-raul',
        'roman-suntem',
        'sa-sa',
        'sunteti-maine'
    ]
)
def test_normalize(
    orthography: Orthography,
    sentences: Tuple[str, str, str, str]
) -> None:
    original = sentences[orthography.value]
    expected = sentences[Orthography.O1.value]

    result = trained_ortho.normalize(original)

    assert result.original_text == original

    assert result.normalized_text == expected, (
        f'\nInput orthography: {orthography.name}'
        f'\nDetected orthography: {result.orthography.name}'
        f'\nProbabilities: {result.orthography_probs}'
        f'\nOriginal:   {original}'
        f'\nExpected:   {expected}'
        f'\nObtained:   {result.normalized_text}'
        f'\nReplacements: {result.replacements}'
    )

    if orthography == Orthography.O1:
        assert not result.replacements
    # end if

    for replacement in result.replacements:
        assert original[
            replacement.start:replacement.end
        ] == replacement.original

        assert result.normalized_text[
            replacement.normalized_start:replacement.normalized_end
        ] == replacement.normalized

        assert replacement.original != replacement.normalized

        assert result.original_offset(
            replacement.normalized_start
        ) == replacement.start

        assert result.original_offset(
            replacement.normalized_end
        ) == replacement.end
    # end for
# end def
