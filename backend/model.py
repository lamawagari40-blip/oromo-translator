"""Neural model architecture — 100% custom PyTorch (no pre-trained weights).

Components:
    Vocab      : custom word-level tokenizer (50,004 tokens)
    Encoder    : 2-layer Bi-LSTM (256 + 256 = 512)
    Attention  : Bahdanau (additive) attention
    Decoder    : 2-layer Uni-LSTM (256)
    Seq2Seq    : wrapper used for training (teacher-forced forward)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Vocab:
    """Word-level vocabulary built from scratch.

    Special IDs (must match training):
        <pad>=0, <sos>=1, <eos>=2, <unk>=3,
        <2om>=4, <2am>=5, <2en>=6
    """
    def __init__(self, sentences=None, min_freq=10):
        self.word2id = {}
        self.id2word = {}

    def encode(self, text):
        tokens = [self.word2id.get(w, self.word2id.get("<unk>", 3))
                  for w in str(text).strip().split()]
        return [self.word2id.get("<sos>", 1)] + tokens + [self.word2id.get("<eos>", 2)]


class Encoder(nn.Module):
    """2-layer bidirectional LSTM encoder."""
    def __init__(self, input_dim, emb_dim, enc_hid_dim, dec_hid_dim, dropout):
        super().__init__()
        self.embedding = nn.Embedding(input_dim, emb_dim)
        self.rnn = nn.LSTM(
            emb_dim,
            enc_hid_dim,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=dropout,
        )
        self.fc = nn.Linear(enc_hid_dim * 2, dec_hid_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src):
        embedded = self.dropout(self.embedding(src))
        outputs, (hidden, cell) = self.rnn(embedded)
        hidden = torch.tanh(
            self.fc(torch.cat((hidden[-2, :, :], hidden[-1, :, :]), dim=1))
        )
        return outputs, hidden


class Attention(nn.Module):
    """Bahdanau (additive) attention.

    score(h, s) = v^T · tanh(W_a [h ; s])
    weights = softmax(score) over source positions
    """
    def __init__(self, enc_hid_dim, dec_hid_dim):
        super().__init__()
        self.attn = nn.Linear((enc_hid_dim * 2) + dec_hid_dim, dec_hid_dim)
        self.v = nn.Linear(dec_hid_dim, 1, bias=False)

    def forward(self, hidden, encoder_outputs):
        batch_size, src_len = encoder_outputs.shape[0], encoder_outputs.shape[1]
        hidden = hidden.unsqueeze(1).repeat(1, src_len, 1)
        energy = torch.tanh(
            self.attn(torch.cat((hidden, encoder_outputs), dim=2))
        )
        return F.softmax(self.v(energy).squeeze(2), dim=1)


class Decoder(nn.Module):
    """2-layer unidirectional LSTM decoder with Bahdanau attention."""
    def __init__(self, output_dim, emb_dim, enc_hid_dim, dec_hid_dim, dropout, attention):
        super().__init__()
        self.output_dim = output_dim
        self.attention = attention
        self.embedding = nn.Embedding(output_dim, emb_dim)
        self.rnn = nn.LSTM(
            (enc_hid_dim * 2) + emb_dim,
            dec_hid_dim,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
        )
        self.fc_out = nn.Linear(
            (enc_hid_dim * 2) + dec_hid_dim + emb_dim, output_dim
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, input, hidden, cell, encoder_outputs):
        input = input.unsqueeze(1)
        embedded = self.dropout(self.embedding(input))

        a = self.attention(hidden[-1], encoder_outputs).unsqueeze(1)
        weighted = torch.bmm(a, encoder_outputs)

        rnn_input = torch.cat((weighted, embedded), dim=2)
        output, (hidden, cell) = self.rnn(rnn_input, (hidden, cell))

        prediction = self.fc_out(
            torch.cat(
                (output.squeeze(1), weighted.squeeze(1), embedded.squeeze(1)),
                dim=1,
            )
        )
        return prediction, hidden, cell


class Seq2Seq(nn.Module):
    """Wrapper holding encoder + decoder (used by loader and training)."""
    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device
