"""Small offline checks for prompt comparison and byte-level BPE replay."""
from pathlib import Path
import re
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import check_templates as audit


class Replay(unittest.TestCase):
    def test_full_byte_coverage_and_multibyte_input(self):
        self.assertEqual(len(set(audit.ALPHABET)), 256)
        self.assertEqual(audit.ALPHABET[32], 'Ġ')
        self.assertEqual(audit.ALPHABET[10], 'Ċ')
        vocab = {token: i for i, token in enumerate(audit.ALPHABET)}
        text = '  漢字 café\r\n🧪'
        self.assertEqual(audit.encode_piece(text, vocab, {}), list(text.encode()))

    def test_merge_priority_and_whole_piece_preference(self):
        vocab = {'a': 0, 'b': 1, 'c': 2, 'ab': 3, 'bc': 4}
        ranks = {'b c': 0, 'a b': 1}
        self.assertEqual(audit.encode_piece('abc', vocab, ranks), [0, 4])
        vocab['abc'] = 5
        self.assertEqual(audit.encode_piece('abc', vocab, ranks), [5])

    def test_special_token_in_user_text_stays_plain(self):
        vocab = {token: i for i, token in enumerate(audit.ALPHABET)}
        vocab['<E>'] = 256
        text = 'a<E>b<E>'
        markers = re.compile('<E>')
        words = re.compile('.+')
        self.assertEqual(audit.replay(text, vocab, {}, words, markers), [97, 256, 98, 256])
        self.assertEqual(audit.replay(text, vocab, {}, words, markers, literal=1), list(b'a<E>b') + [256])


class Templates(unittest.TestCase):
    def test_reference_parses_tool_arguments_without_altering_wire_format(self):
        body = dict(audit.fixtures('<EOS>'))['tool_history']
        messages, options = audit.reference('qwen4', body)
        self.assertEqual(options['reasoning_effort'], 'off')
        self.assertFalse(options['enable_thinking'])
        self.assertEqual(messages[2]['tool_calls'][0]['function']['arguments'], {'path': 'a.py'})
        self.assertEqual(body['messages'][2]['tool_calls'][0]['function']['arguments'], '{"path":"a.py"}')
        _, options = audit.reference('inkling', body)
        self.assertEqual(options['reasoning_effort'], 'none')

    def test_mismatches_cannot_be_reported_as_parity(self):
        baseline = dict(name='sample', text='π', reference_text='π', ids=[5], flat_ids=[5],
                        decoded='π', count=1, eos_id=7)
        self.assertTrue(audit.check_case(**baseline)['flat_ids_match'])
        for field, value in [('reference_text', 'p'), ('flat_ids', [9]), ('decoded', 'p'),
                             ('count', 2), ('name', 'literal_eos')]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit.check_case(**{**baseline, field: value})

    def test_tampered_archive_cannot_start_pinned_python(self):
        import prepare_peer
        here = Path(__file__)
        bad = [(here, here.stat().st_size, '0'*64, '')]
        with patch.object(prepare_peer, 'FILES', bad), patch('sys.argv', ['check_templates.py']), \
             patch.object(audit.subprocess, 'run') as run:
            with self.assertRaisesRegex(ValueError, 'archive mismatch'):
                audit.main()
        run.assert_not_called()


if __name__ == '__main__':
    unittest.main()
