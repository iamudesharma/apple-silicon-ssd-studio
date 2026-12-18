"""Pinned target layouts for the two offline Metal models."""
from dataclasses import dataclass
import hashlib
from pathlib import Path
import stat

from header import header
from run import FILES, MODEL_ID, ROOT

INKLING = ('Inkling-2-Mini-UD-IQ2_XXS.gguf', 8486237632,
           '2f953a44281cf861b19ccfdb2ce65f7648e1e92bda4af3729893604fd907c544')


def safe_context(model,kv_format,trial=None):
    """Context includes reply space. Actual input tests are in results/dual."""
    if model=='qwen4':
        return 204800
    if kv_format!='int8':
        return 16384
    return 135168 if trial else 66560


@dataclass(frozen=True)
class Target:
    key: str
    alias: str
    repo: str
    blocks: int
    experts: int
    files: tuple

    def validate(self, location=None, digest=False):
        paths=[]
        for name,size,sha in self.files:
            path=Path(location) if location is not None else (
                Path.home()/'Downloads'/name if self.key=='inkling' else ROOT/'models'/name)
            if location is not None and self.key!='inkling':
                raise ValueError('only Inkling accepts an external file path')
            info=path.stat()
            if not stat.S_ISREG(info.st_mode) or info.st_size!=size or info.st_blocks*512<size-1024*1024:
                raise ValueError(f'expected a complete nonsparse {size}-byte GGUF at {path}')
            with path.open('rb') as f:
                if digest:
                    from prepare_peer import sequential_read
                    sequential_read(f)
                    if hashlib.file_digest(f,'sha256').hexdigest()!=sha:
                        raise ValueError(f'GGUF SHA-256 mismatch at {path}')
                f.seek(0)
                h,tensors,start=header(f)
            offsets=sorted(v[2] for v in tensors.values())
            if not offsets or offsets[0] or any(i%32 for i in offsets) or len(offsets)!=len(set(offsets)) or offsets[-1]+start>=size:
                raise ValueError(f'invalid tensor offsets at {path}')
            if self.key=='inkling':
                metadata={'general.architecture':b'inkling2_loop','tokenizer.ggml.pre':b'inkling2',
                          'inkling2_loop.block_count':24,'inkling2_loop.expert_count':128,
                          'inkling2_loop.expert_used_count':8,'inkling2_loop.loop.count':3,
                          'inkling2_loop.loop.start':6,'inkling2_loop.loop.end':18,
                          'inkling2_loop.embedding_length':2304,'inkling2_loop.context_length':1048576}
                if len(tensors)!=744 or not h.get('tokenizer.chat_template'):
                    raise ValueError('expected the Inkling Mini tokenizer, template and 744 tensors')
                shapes={'ffn_gate_up_exps':[2304,2304,128],'ffn_down_exps':[1152,2304,128]}
            elif not paths:
                metadata={'general.architecture':b'qwen4exp','qwen4exp.expert_count':256,
                          'qwen4exp.expert_used_count':8,'qwen4exp.block_count':41}
                shapes={'ffn_gate_exps':[2048,512,256],'ffn_up_exps':[2048,512,256],
                        'ffn_down_exps':[512,2048,256]}
            else:
                metadata={}
                shapes={}
                if tensors!={'per_layer_token_embd.weight':([128,160003584],20,0)}:
                    raise ValueError('expected the original IQ4_NL Engram table')
            for k,v in metadata.items():
                if h.get(k,(None,None))[1]!=v:
                    raise ValueError(f'unexpected {k} at {path}')
            for il in range(self.blocks):
                for key,dims in shapes.items():
                    tensor=f'blk.{il}.{key}.weight'
                    if tensors.get(tensor,(None,))[0]!=dims:
                        raise ValueError(f'incompatible {tensor} at {path}')
            paths.append(path.absolute())
        return paths[0]

    def check_ready(self,state,context=None):
        if state['instance']['model']!=self.repo:
            raise ValueError('model identity mismatch')
        if context and state['maximum_context_tokens']<context:
            raise ValueError(f"requested {context} positions but engine offers {state['maximum_context_tokens']}")
        e=state.get('streamed_experts') or {}
        if not isinstance(e,dict) or e.get('experts')!=self.blocks*self.experts or e.get('failure'):
            raise ValueError(f"wrong or failed expert store for {self.key}")
        if self.key=='qwen4':
            if e.get('staging_bytes')!=293601280:
                raise ValueError('full Qwen staging is unavailable')
            table=state.get('streamed_table')
            if not isinstance(table,dict) or table.get('table_bytes')!=11520258048:
                raise ValueError('Qwen Engram is absent or changed')
        elif e.get('staging_bytes')!=438304768:
            raise ValueError('Inkling staging is unavailable')


TARGETS={
    'qwen4':Target('qwen4',MODEL_ID,'local/Qwen4-35B-A3B-GGUF:UD-IQ2_XXS',40,256,tuple(FILES)),
    'inkling':Target('inkling','inkling-2-mini','local/Inkling-2-Mini-GGUF:UD-IQ2_XXS',24,128,(INKLING,)),
}
