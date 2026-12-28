"""Pure relevance tests use synthetic source text, never government guidance."""
import unittest
from govassist.relevance import concepts, tokens, source_spans, rank_spans

NOTICE = (
    'यो काल्पनिक परीक्षण सूचना हो। '
    '१. नेपाली नागरिकका हकमाः परीक्षण कागजात अल्फा वा परीक्षण परिचयपत्र साथमा राख्नुहोस्। '
    '२. भारतीय नागरिकका हकमाः परीक्षण कागजात बिटा वा परीक्षण परिचयपत्र साथमा राख्नुहोस्। '
    '३. सुरक्षा जाँचः परीक्षण जाँचमा सहयोग गर्नुहोस्।'
)
NEPALI = 'नेपाली नागरिकहरूका लागि आवश्यक पर्ने कागजातहरू के-के हुन्?'
INDIAN = 'भारतीय नागरिकका लागि कुन-कुन परिचय खुल्ने कागजात उल्लेख गरिएको छ?'

class Relevance(unittest.TestCase):
    def ranked(self, question, text=NOTICE):
        return rank_spans(question, [(span, {}) for span in source_spans(text)], 4)

    def test_devanagari_marks_are_not_fragment_tokens(self):
        self.assertEqual(set(concepts('भारतीय')), {'indian'})
        self.assertNotIn('रत', tokens('भारतीय'))
        self.assertEqual(set(concepts('कागजातहरूका')), {'documents'})
        self.assertEqual(set(concepts('ग्रहको')), {'ग्रह'})
        self.assertIn('राहदानी', tokens('passport'))

    def test_citizen_sections_are_distinct_literal_source_slices(self):
        nepali, indian = self.ranked(NEPALI), self.ranked(INDIAN)
        self.assertEqual(len(nepali), 1)
        self.assertEqual(len(indian), 1)
        self.assertIn('अल्फा', nepali[0][1].text)
        self.assertNotIn('बिटा', nepali[0][1].text)
        self.assertIn('बिटा', indian[0][1].text)
        self.assertNotIn('अल्फा', indian[0][1].text)
        for _, span, _ in nepali + indian:
            self.assertEqual(NOTICE[span.start:span.end], span.text)

    def test_unrelated_or_missing_fee_information_is_not_answered(self):
        for question in ['मंगल ग्रहको तापक्रम कति छ?', 'astronomy Jupiter moons', 'नेपाली नागरिकका लागि शुल्क कति हो?', 'के के हुन्?']:
            with self.subTest(question=question):
                self.assertEqual(self.ranked(question), [])

    def test_both_groups_can_cite_different_sections_on_the_same_page(self):
        result = self.ranked('नेपाली र भारतीय नागरिकका कागजातहरू के के हुन्?')
        self.assertEqual(len(result), 2)
        self.assertTrue(any('अल्फा' in span.text for _, span, _ in result))
        self.assertTrue(any('बिटा' in span.text for _, span, _ in result))

    def test_repeated_headings_across_documents_still_enforce_scope(self):
        spans = list(source_spans(NOTICE))
        result = rank_spans(NEPALI, [(span, {'copy': i}) for i in range(2) for span in spans], 4)
        self.assertTrue(result)
        self.assertTrue(all('अल्फा' in span.text and 'बिटा' not in span.text for _, span, _ in result))

    def test_english_questions_use_the_same_source_groups(self):
        self.assertIn('अल्फा', self.ranked('Which documents are required for Nepali citizens?')[0][1].text)
        self.assertIn('बिटा', self.ranked('Which identity documents are mentioned for Indian citizens?')[0][1].text)

if __name__ == '__main__': unittest.main()
