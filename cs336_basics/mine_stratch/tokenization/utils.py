import mmap
import os
import time
from collections.abc import Iterator
from loguru import logger
from ._types import Token

## 推进猜想区块边界，直到我们找到第一个特殊字符
## 这里我们处理三种边界情况 ，一是特殊字符截断；二是文件边界，三是正确情况
def find_frist_token (
    file,
    start_pos, 
    spcial_token: bytes, 
    file_size: int,
    block_size: int
) -> int :
    ## 我们设定一个 缓冲区 用于处理跨区块时特殊字符被分割问题
    buf = b""
    overlap = len(spcial_token)-1
    ## 调整file 读取指针的位置
    file.seek(start_pos)
    pos = start_pos
    
    while pos < file_size:
        chunk = file.read(block_size)
        if not chunk:
            break
        # target 是 token 在 ckunk 中的位置
        buf += chunk
        ## 这里的buf 分两种情况 ，一是find无效，自然封接上一个区块的最后12个字节
        ## 如果find有效 ， 缓冲区无作用
        target = buf.find(spcial_token)
        if target != -1:
            return pos - (len(buf) - len(chunk)) + target
        buf = buf[-overlap:] if overlap > 0 else b""
        pos += len(chunk)
    return -1


def find_chunk_boundaries(
    file_path: str,
    desired_num_chunks: int,
    split_special_token: Token,
    desize_bytes: int | None = None,
) -> list[int]:
    start = time.time()
    chunk_boundaries = []
    file_size = os.path.getsize(file_path)
    if desize_bytes is not None:
        desired_num_chunks = file_size // desize_bytes

    with open(file_path, "r+b") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        chunk_size = file_size // desired_num_chunks

        chunk_boundaries.append(0)

        for i in range(1, desired_num_chunks):
            target_pos = i * chunk_size
            found_at = mm.find(split_special_token, target_pos)

            if found_at != -1:
                chunk_boundaries.append(found_at)
            else:
                 chunk_boundaries.append(file_size)
                 break
             
        chunk_boundaries.append(file_size)
    end_time = time.time()
    logger.info(f"Chunk boundary finding took {end_time - start:.2f} seconds.")
    return sorted(list(set(chunk_boundaries)))


class FileChunkIterator:
    def __init__(self, file_path: str, boundaries: list[int], return_bytes: bool = True):
        self.file_path = file_path
        self.boundaries = boundaries
        self.return_bytes = return_bytes

    def __len__(self) -> int:
        return max(0, len(self.boundaries) - 1)

    def __iter__(self) -> Iterator[bytes] | Iterator[str]:
        with open(self.file_path, "rb") as f, mmap.mmap(f.fileno(), length=0, access=mmap.ACCESS_READ) as mm:
            for i in range(len(self.boundaries) - 1):
                start = self.boundaries[i]
                end = self.boundaries[i + 1]
                chunk = mm[start:end]

                if self.return_bytes:
                    yield chunk
                else:
                    yield chunk.decode("utf-8", errors="replace")


def make_file_str_iter(file_path: str, boundaries: list[int], return_bytes: bool = True) -> FileChunkIterator:
    return FileChunkIterator(file_path, boundaries, return_bytes)