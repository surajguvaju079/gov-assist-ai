"""Conservative lexical relevance over exact source spans, without a language model."""
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

STOP = set('a an the is are how what where when do does i my to for of and in on can me please tell about this that which required require mentioned needed should carry information'.split())
STOP.update('why did was were has have had be been being'.split())
STOP.update('their your our find at any'.split())
STOP.update('के कुन कसरी कहाँ कहिले कति किन को हो हुन् हुन छ छन् थियो थिए लागि बारे सम्बन्धी अनुसार उल्लेख गरिएको गरिएका आवश्यक पर्ने पर्छ पर्दछ चाहिने केके साथमा खुल्ने खुलने हक हकमा बताउनु भन्नुहोस् दिनुहोस् कृपया तथा वा र एवम्'.split())
SUFFIXES = sorted({'हरूका', 'हरुको', 'हरूको', 'हरूलाई', 'हरुलाई', 'हरुका', 'हरूमा', 'हरुमा', 'हरू', 'हरु', 'लाई', 'बाट', 'सँग', 'का', 'को', 'की', 'मा', 'ले'}, key=len, reverse=True)
ALIASES = {
    'passport': {'passport', 'passports', 'राहदानी', 'पासपोर्ट'},
    'department': {'department', 'departments', 'विभाग'},
    'application': {'application', 'applications', 'आवेदन'},
    'form': {'form', 'forms', 'फाराम', 'फर्म'},
    'demand': {'demand', 'माग'},
    'increase': {'increase', 'increased', 'increasing', 'वृद्धि', 'बढाइएको', 'बढाएको', 'बढाउनु'},
    'applicant': {'applicant', 'applicants', 'आवेदक', 'सेवाग्राही'},
    'appointment': {'appointment', 'appointments', 'अपोइन्टमेन्ट'},
    'date': {'date', 'dates', 'मिति'},
    'time': {'time', 'times', 'समय'},
    'visit': {'visit', 'visits', 'attend', 'attending', 'उपस्थित'},
    'bottom': {'bottom', 'तल्लो', 'तल्लोभाग'},
    'right': {'right', 'दायाँ', 'दायाँपट्टि', 'दायाँप्टि'},
    'left': {'left', 'बायाँ', 'बायाँपट्टि'},
    'top': {'top', 'माथिल्लो', 'माथिल्लोभाग'},
    'citizenship': {'citizenship', 'नागरिकता'},
    'citizen': {'citizen', 'citizens', 'नागरिक'},
    'identity': {'identity', 'identification', 'परिचय', 'परिचयपत्र', 'पहिचान'},
    'tax': {'tax', 'कर'},
    'license': {'license', 'licence', 'अनुमतिपत्र'},
    'documents': {'document', 'documents', 'कागजात'},
    'fee': {'fee', 'fees', 'cost', 'शुल्क', 'दस्तुर', 'लागत'},
    'deadline': {'deadline', 'म्याद'},
    'duration': {'duration', 'समयावधि'},
    'age': {'age', 'उमेर'},
    'nepali': {'nepali', 'nepalese', 'नेपाली'},
    'indian': {'indian', 'भारतीय'},
}
CANONICAL = {word: key for key, words in ALIASES.items() for word in words}


def words(text):
    # Python's regex \w excludes Devanagari vowel signs. Keep combining marks
    # attached to their letters, and treat punctuation as word boundaries.
    word = []
    for character in unicodedata.normalize('NFC', text).lower():
        if character in ('\u200c', '\u200d'):
            continue
        if unicodedata.category(character)[0] in ('L', 'M', 'N'):
            word.append(character)
        elif word:
            yield ''.join(word)
            word = []
    if word:
        yield ''.join(word)


def stem(word):
    if word in CANONICAL or word in STOP:
        return word
    if any('\u0900' <= character <= '\u097f' for character in word):
        for suffix in SUFFIXES:
            if word.endswith(suffix) and len(word) - len(suffix) >= 3:
                return word[:-len(suffix)]
    return word


def concepts(text):
    result = []
    for word in words(text):
        word = stem(word)
        if word in STOP or word.isnumeric() or len(word) < 2:
            continue
        result.append(CANONICAL.get(word, word))
    return Counter(result)


def tokens(text):
    # Preserve the bilingual expansion exposed to older lexical callers/tests.
    result = concepts(text)
    for term in list(result):
        for alias in ALIASES.get(term, set()):
            result.setdefault(alias, result[term])
    return result


@dataclass(frozen=True)
class SourceSpan:
    start: int
    end: int
    text: str
    heading: str


NUMBERED = re.compile(r'(?<!\S)[0-9०-९]{1,2}[.)।]\s*(?=[^\s0-9०-९])')
SENTENCE_END = re.compile(r'[।!?]+(?:\s+|$)|\.(?:\s+|$)')


def source_spans(text):
    """Keep numbered sections together, including qualifications and list items.

    Return literal source slices so citations remain checkable. This also works
    over page snapshots saved before section-aware retrieval was introduced.
    """
    boundaries = [m.start() for m in NUMBERED.finditer(text)]
    regions = [(0, boundaries[0], False)] if boundaries and boundaries[0] else []
    regions.extend((start, boundaries[i + 1] if i + 1 < len(boundaries) else len(text), True)
                   for i, start in enumerate(boundaries))
    if not boundaries:
        regions = [(0, len(text), False)]
    for start, end, numbered in regions:
        region = text[start:end]
        header = re.search(r'[:ः]', region[:100])
        heading = region[:header.start()] if header else ''
        # Short numbered items are complete evidence units. Long/unstructured
        # text is split into sentences; retain the parent heading for scope.
        cuts = [0, len(region)] if numbered and len(region) <= 1200 else [0] + [m.end() for m in SENTENCE_END.finditer(region)] + [len(region)]
        for left, right in zip(cuts, cuts[1:]):
            raw = region[left:right]
            leading = len(raw) - len(raw.lstrip())
            excerpt = raw.strip()
            if len(excerpt) < 8:
                continue
            local_header = re.search(r'[:ः]', excerpt[:100])
            scope = heading or (excerpt[:local_header.start()] if local_header else '')
            offset = start + left + leading
            yield SourceSpan(offset, offset + len(excerpt), excerpt, scope)


def rank_spans(question, candidates, limit):
    """Rank (SourceSpan, metadata) pairs. Unknown terms count against coverage."""
    query = set(concepts(question))
    if not query:
        return []
    counts = [concepts(span.text) for span, _ in candidates]
    headers = [set(concepts(span.heading)) for span, _ in candidates]
    # Discriminating section headings keep e.g. Nepali/Indian requirements
    # apart. Shared words such as 'citizen' do not establish a section scope.
    heading_counts = Counter(term for header in {frozenset(h) for h in headers if h} for term in header)
    specific = {term for term, count in heading_counts.items() if count == 1}
    anchors = query & specific
    frequencies = Counter(term for count in counts for term in count)
    total = len(candidates)
    idf = {term: math.log(1 + (total - frequencies[term] + 0.5) / (frequencies[term] + 0.5)) for term in query}
    requested_fields = query & {'fee', 'deadline', 'duration', 'age'}
    # A location question about printed date/time fields needs the sentence
    # describing their position, rather than only the attendance instruction.
    field_location = bool({'where', 'कहाँ'} & set(words(question))) and bool(query & {'date', 'time'})
    location_spans = {span for (span, _), count in zip(candidates, counts)
                      if field_location and (query & {'date', 'time'}).issubset(count)
                      and {'bottom', 'top', 'right', 'left'} & count.keys()}
    scores = []
    for index, ((span, metadata), count) in enumerate(zip(candidates, counts)):
        if anchors and not (headers[index] & anchors):
            continue
        matched = query & count.keys()
        if not matched or len(matched) / len(query) < 0.34 or not requested_fields.issubset(count):
            continue
        # Weight literal terms and coverage; avoid letting long notice headers
        # win simply because they contain many generic words.
        coverage = sum(idf[term] for term in matched) / sum(idf.values())
        score = sum(idf[term] * min(count[term], 2) for term in matched) * coverage / (1 + 0.015 * len(count))
        if score > 0:
            scores.append((score, span, metadata))
    scores.sort(key=lambda item: (item[1] in location_spans, item[0]), reverse=True)
    if not scores:
        return []
    return [item for item in scores if item[0] >= scores[0][0] * 0.55][:limit]
