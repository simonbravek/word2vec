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


def main() -> None:
    corpus_vocabulary = CorpusVocabulary(
        chain(brown.words(), reuters.words(), gutenberg.words())
    )

    w2v_trainer = Word2VecTrainer(corpus_vocabulary)
    w2v_trainer.train(cfg.EPOCHS)

    cfg.OUTPUT.mkdir(parents=True, exist_ok=True)
    save_weights(cfg.OUTPUT / "vectors.txt", corpus_vocabulary.vocab, w2v_trainer.w_in)
    save_loss(cfg.OUTPUT / "loss_history.txt", w2v_trainer.loss_history)
    plot_history(
        cfg.OUTPUT / "loss_plot.png", w2v_trainer.iterations, w2v_trainer.loss_history
    )


if __name__ == "__main__":
    main()
