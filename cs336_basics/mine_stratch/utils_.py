import os 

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
        target = chunk.find(spcial_token)
        if target != -1:
            return pos - (len(buf) - len(chunk)) + target
        buf = buf[-overlap:] if overlap > 0 else b""
        pos += len(chunk)
    return -1