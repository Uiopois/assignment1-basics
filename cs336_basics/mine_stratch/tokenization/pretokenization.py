import os 
import time 
from loguru import logger 
import tqdm
from abc import ABC, abstractmethod
from collections.abc import Iterator
from multiprocessing import Pool
from collections import defaultdict,Counter
from .utils import find_frist_token
import regex as re 
from line_profiler import profile 

type PreTokenCount = bytes
type Token = bytes
type Chunk = bytes

file = "data/owt_valid.txt"
split_token = b"<|endoftext|>"
special_tokens = [b"<|endoftext|>", b"<|startoftext|>"]

def find_chunk_boundaries(file:str ,
                          desired_num_chunks: int,
                          split_special_token: bytes,
                          desired_chunk_size:int | None = None
                          ) -> list[int]:
    assert isinstance(split_special_token,bytes),"split_spcial_token must is bytes"
    """
    we want get the chunk_boundaires , 
    first we spilt the file thought the chunk_num or the num_bytes
    """
    start_time = time.time()
    
    chunk_boundaries = []
    file_size = os.path.getsize(file)
    
    if desired_chunk_size is not None:
        desired_num_chunks = file_size // desired_chunk_size
        
    with open(file, "rb") as f:
        desired_chunk_size = file_size// desired_num_chunks
        chunk_boundaries.append(0)
        
        for i in range(1,desired_num_chunks):
            start_pos = i*desired_chunk_size
            f.seek(start_pos)
            mini_chunk_size = 4096
            target_pos = find_frist_token(f, 
                                          start_pos,
                                          split_special_token,
                                          file_size,
                                          mini_chunk_size)
            if target_pos != -1:
                chunk_boundaries.append(target_pos)
            else:
                chunk_boundaries.append(file_size)
                break
        chunk_boundaries.append(file_size)
    end_time = time.time()
    logger.info(f"Chunk boundary finding took {end_time - start_time:.2f} seconds.")
    return sorted(list(set(chunk_boundaries)))
    

class PreTokenizer(ABC):
    
    def _process_chunk(self, chunk: Chunk, special_tokens: list[Token]) -> PreTokenCount:
        """
        Process a single chunk of text and return the pre-token counts.

        Args:
            chunk (Chunk / bytes): The chunk of text to process.

        Returns:
            PreTokenCount: A dictionary-like object mapping pre-tokens to their counts.
        """
       ## Chunk we change to decode mode to split str 
       ## str模式去分割
        pre_token_pair = defaultdict(int)
        pattern  = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
        
        special_tokens_str = [t.decode("utf-8") for t in special_tokens]
        pattern_chunk = "|".join([re.escape(token) for token in special_tokens_str])
        
        for mini_chunk in re.split(pattern_chunk,chunk.decode("UTF-8")):
            pre_token = re.findall(pattern,mini_chunk)
            pre_token = [k.encode("UTF-8") for k in pre_token]
            pre_token = Counter(pre_token)
            
            
            for pre_tokens , count in pre_token.items():
                pre_token_pair[pre_tokens] += count
        return pre_token_pair
    ## Thie is a dic with the key types is str 
                   
# chunk = b"hello<|endoftext|>world<|padding|>foo"
# pattern = b"<\\|endoftext\\|>|<\\|padding\\|>"
# re.split(pattern, chunk)
# → [b"hello", b"world", b"foo"]

    def pre_tokenize(self, str_bytes: bytes, 
                     special_token_list: list[Token]) -> Iterator[Token]:
        """
        Pre-tokenize the given bytes string.

        Args:
            str_bytes (bytes): The input bytes string to pre-tokenize.
            special_token_list (list[Token]): The list of special tokens.
        Returns:
            Iterator[Token]: An iterator over the pre-tokens.
        """
        
        str_bytes  =  str_bytes.decode("UTF-8")
        str_special_token_list = []
        for i in range(len(special_token_list)):
            new = special_token_list[i].decode("UTF-8")
            str_special_token_list.append(new)  
        special_token_list = sorted(str_special_token_list, key=len, reverse=True)  # match longer tokens first
        
        special_token_pattern = (
            "|".join([re.escape(token) for token in special_token_list]) if special_token_list else ""
        )
        special_token_pattern = "(" + special_token_pattern + ")"
        
        pattern = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
        
        ## 先按照special_token分割送进来的str_bytes ,形成mini_chunks,再pattern mini_chunks
        if str_special_token_list:
            for mini_chunk in re.splititer(special_token_pattern, str_bytes):
                if mini_chunk in str_special_token_list:
                    yield mini_chunk.encode("UTF-8")
                    continue
                for token_match in re.finditer(pattern, mini_chunk):
                    yield token_match.group().encode("UTF-8")
        else:
            for token_match in re.finditer(pattern, str_bytes):
                yield token_match.group().encode("UTF-8")
        
    @staticmethod
    def _merge_pre_token_counts(*pre_token_counts: PreTokenCount) -> PreTokenCount:
        
        """Merge multiple PreTokenCount dictionaries into one.
    
         Returns:
             PreTokenCount: The merged PreTokenCount.
         """
         
        merged_pre_token_count: PreTokenCount = defaultdict(int)
        for pre_token_count in pre_token_counts:
            for pre_token, count in pre_token_count.items():
                merged_pre_token_count[pre_token] += count
        return merged_pre_token_count
    

    @abstractmethod
    def __call__(self, file_path: str, split_special_token: Token, special_tokens: list[Token]) -> PreTokenCount:
        """
        Pre-tokenize the given corpus.

        Args:
            corpos_path (str): Path to the corpus file.
            split_special_token (token): The special token used to split the corpus.
            special_tokens (list[Token]): List of special tokens.

        Returns:
            PreTokenCount: A dictionary-like object mapping pre-tokens to their counts.
        """


@profile
class MultiProcessPreTokenizer(PreTokenizer):
    
    def _process_chunk_with_boundry(
        self, 
        file_path: str, 
        start: int,
        end: int, 
        special_tokens: list[Token]
    ) -> PreTokenCount:
        with open(file_path , "rb") as f:
            f.seek(start)
            chunk =  f.read(end - start)
            pre_tokens_count = self._process_chunk(chunk , special_tokens)
            return pre_tokens_count 
        ## defaultdict(<class 'int'>, {'u': 1, ...}
                        
    def __call__(self, file_path:str 
                 , split_special_token:bytes,
                 special_tokens):
        final_pre_token_count = defaultdict(int)
        
        start_time = time.time()
        file_size = os.path.getsize(file_path)
        num_cpu = os.cpu_count()
        
        num_chunks = num_cpu * 80
        chunk_boundary = find_chunk_boundaries(
            file_path,
            desired_num_chunks= num_chunks,
            split_special_token = split_special_token,
        )
        
        chunks_args = []
        for i in range(len(chunk_boundary)-1):
            ## This is a list includes the  bytes locating per boundaries 
            start = chunk_boundary[i]
            end = chunk_boundary[i+1]
            chunks_args.append((file_path,start,end, special_tokens))
            
        logger.info(f"Splitting task into {len(chunks_args)} chunks.")
        
        with Pool(processes=num_cpu ) as pool:
            chunk_results = pool.imap_unordered(self._worker_wrapper,chunks_args)
            for result in chunk_results:
                for token,counts in result.items():
                    final_pre_token_count[token] += counts
        
        end_time = time.time()
        logger.info(
            "Takes {:.2f} seconds to pre-tokenize, speed: {:.2f} bytes/second",
            end_time - start_time,
            file_size / (end_time - start_time),
        )
        return final_pre_token_count
    ## 
            
    @staticmethod
    def _worker_wrapper(args):
        tokenizer_instance = MultiProcessPreTokenizer()
        return tokenizer_instance._process_chunk_with_boundry(*args)
    
if __name__ == "__main__":
    file = "data/owt_valid.txt"
    split_token = b"<|endoftext|>"
    special_tokens = [b"<|endoftext|>", b"<|startoftext|>"]
    tokenizer_mp = MultiProcessPreTokenizer()
    tokenizer_mp(file, split_token, special_tokens)
    tokenizer = MultiProcessPreTokenizer()
    tokenizer(file, split_token, special_tokens)
