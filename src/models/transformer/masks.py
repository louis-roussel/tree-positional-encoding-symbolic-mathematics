import torch

def get_padding_mask(x: torch.tensor, PAD_IDX: int):
    """
    Mask to hide padding tokens
    Input : 
        (e.g with shape :  [seq_len, batch_size]but could be [batch_size, seq_len])
        tensor([[ 0,  0],
                [ 6,  4],
                [ 3,  6],
                [12,  9],
                [ 5,  3],
                [ 1,  4],
                [ 2,  7],
                [ 2,  8],
                [ 2, 42],
                [ 2,  1]])

    Output : 
        tensor([[False, False],
                [False, False],
                [False, False],
                [False, False],
                [False, False],
                [False, False],
                [ True, False],
                [ True, False],
                [ True, False],
                [ True, False]])
    """
    return (x == PAD_IDX)

def get_able_to_peak_mask(seq_len):
    """
    If you have a tensor of shape [seq_len, batch_size]
    And want to make an attention mask where every token can look to everyone,
    then use this function. True would mean that you can't look.
    You have : 
    tensor([[ 0,  0],
            [ 6,  4],
            [ 3,  6],
            [12,  9],
            [ 5,  3],
            [ 1,  4],
            [ 2,  7],
            [ 2,  8],
            [ 2, 42],
            [ 2,  1]])
    So, seq_len is 10 
    Input : 
        seq_len = 10
    Output :
        tensor([[False, False, False, False, False, False, False, False, False, False],
                [False, False, False, False, False, False, False, False, False, False],
                [False, False, False, False, False, False, False, False, False, False],
                [False, False, False, False, False, False, False, False, False, False],
                [False, False, False, False, False, False, False, False, False, False],
                [False, False, False, False, False, False, False, False, False, False],
                [False, False, False, False, False, False, False, False, False, False],
                [False, False, False, False, False, False, False, False, False, False],
                [False, False, False, False, False, False, False, False, False, False],
                [False, False, False, False, False, False, False, False, False, False]])
    """
    return torch.zeros((seq_len, seq_len)).type(torch.bool)


def get_no_peak_mask(seq_len):
    """
    On the example below, the third token of the third line can't look further on the right (i.e end of the sequence).
    Input: 
        seq_len = 10
    Output :
        tensor([[0., -inf, -inf, -inf, -inf, -inf, -inf, -inf, -inf, -inf],
                [0., 0., -inf, -inf, -inf, -inf, -inf, -inf, -inf, -inf],
                [0., 0., 0., -inf, -inf, -inf, -inf, -inf, -inf, -inf],
                [0., 0., 0., 0., -inf, -inf, -inf, -inf, -inf, -inf],
                [0., 0., 0., 0., 0., -inf, -inf, -inf, -inf, -inf],
                [0., 0., 0., 0., 0., 0., -inf, -inf, -inf, -inf],
                [0., 0., 0., 0., 0., 0., 0., -inf, -inf, -inf],
                [0., 0., 0., 0., 0., 0., 0., 0., -inf, -inf],
                [0., 0., 0., 0., 0., 0., 0., 0., 0., -inf],
                [0., 0., 0., 0., 0., 0., 0., 0., 0., 0.]])
    """
    mask = (torch.triu(torch.ones((seq_len, seq_len))) == 1).transpose(0, 1)
    mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0)) 
    return mask