# H4c-Wiederholung: 78er Thinking-aus-IDs aus den 76er One-Shot-IDs. Auf der Box in ~/src/iee/PolyStrata/terminal mit
# ~/src/iee/venv-poly/bin/python laufen lassen. Prüft, dass das Rendern ohne Schalter exakt die alten IDs ergibt.
import sys
sys.path.insert(0, '.'); sys.path.insert(0, 'tools')
from pathlib import Path
from serve.frontend import ChatTemplate
from strata_tokenizer import Tokenizer
tok = Tokenizer.from_gguf(str(Path('~/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf').expanduser()))
tpl = ChatTemplate(Path('~/src/iee/poly/tokenizer/tokenizer/chat_template.jinja').expanduser())
old = [int(x) for x in open(Path('~/src/iee/raw/phaseG/poly-chat-ids.txt').expanduser()).read().strip().split(',')]
txt = tok.decode(old)
assert txt.count('<|im_start|>') == 3
user = txt.split('<|im_start|>user\n', 1)[1].split('<|im_end|>', 1)[0]
sysm = txt.split('<|im_start|>system\n', 1)[1].split('<|im_end|>', 1)[0]
msgs = [{'role': 'system', 'content': sysm}, {'role': 'user', 'content': user}]
on = tok.encode(tpl.render(msgs), parse_special=True)
off = tok.encode(tpl.render(msgs, enable_thinking=False), parse_special=True)
assert on == old, 'Render ohne Schalter weicht von den alten IDs ab'
print('off', len(off), tok.decode(off[-7:]).encode('unicode_escape').decode())
open(Path('~/src/iee/raw/phaseG/poly-chat-ids-nothink.txt').expanduser(), 'w').write(','.join(map(str, off)) + '\n')
