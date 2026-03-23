from itertools import chain

from nltk.corpus import brown, gutenberg, reuters

import config as cfg
from word2vec import (
    CorpusVocabulary,
    Word2VecTrainer,
    plot_history,
    save_loss,
    save_weights,
)

CorpVocab = CorpusVocabulary(chain(brown.words(), reuters.words(), gutenberg.words()))

Trainer = Word2VecTrainer(CorpVocab)
Trainer.train(cfg.EPOCHS)


save_weights(cfg.OUTPUT / "vectors.txt", CorpVocab.vocab, Trainer.w_in)
save_loss(cfg.OUTPUT / "loss_history.txt", Trainer.loss_history)
plot_history(cfg.OUTPUT / "loss_plot.png", Trainer.iterations, Trainer.loss_history)
