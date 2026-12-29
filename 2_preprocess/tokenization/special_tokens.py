"""Special token IDs — must match the training vocabulary.

Order in vocab_trilingual.pkl (50,004 tokens):
    0  <pad>
    1  <sos>
    2  <eos>
    3  <unk>
    4  <2om>
    5  <2am>
    6  <2en>
"""

PAD_TOKEN = "<pad>"
SOS_TOKEN = "<sos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"

TAG_OM = "<2om>"
TAG_AM = "<2am>"
TAG_EN = "<2en>"

PAD_ID = 0
SOS_ID = 1
EOS_ID = 2
UNK_ID = 3

TAG_OM_ID = 4
TAG_AM_ID = 5
TAG_EN_ID = 6

# Language code → routing tag
LANG_TO_TAG = {
    "om": TAG_OM,
    "am": TAG_AM,
    "en": TAG_EN,
}

LANG_TO_TAG_ID = {
    "om": TAG_OM_ID,
    "am": TAG_AM_ID,
    "en": TAG_EN_ID,
}

SPECIAL_TOKENS = {
    PAD_TOKEN: PAD_ID,
    SOS_TOKEN: SOS_ID,
    EOS_TOKEN: EOS_ID,
    UNK_TOKEN: UNK_ID,
    TAG_OM: TAG_OM_ID,
    TAG_AM: TAG_AM_ID,
    TAG_EN: TAG_EN_ID,
}
