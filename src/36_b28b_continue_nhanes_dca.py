# ==========================================================
# STEP B28b: CONTINUATION OF B28, part [D] only (NHANES DCA, M2)
# Run in the SAME session right after B28 stopped. It restores the
# B4 function build_rnn (B28 had overwritten it) and uses dca1,
# upd, evl, y_u and y_e that B28 already created.
# ==========================================================
def build_rnn(n_features, p, bidirectional):
    tf.keras.utils.set_random_seed(SEED)
    inp = tf.keras.Input(shape=(n_features, 1))
    rnn = tf.keras.layers.LSTM(p["units"])
    x = tf.keras.layers.Bidirectional(rnn)(inp) if bidirectional \
        else rnn(inp)
    x = tf.keras.layers.Dropout(p["dropout"])(x)
    x = tf.keras.layers.Dense(p["dense"], activation="relu")(x)
    out = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    m = tf.keras.Model(inp, out)
    m.compile(optimizer=tf.keras.optimizers.Adam(p["lr"]),
              loss="binary_crossentropy",
              metrics=[tf.keras.metrics.AUC(curve="PR", name="pr_auc"),
                       tf.keras.metrics.AUC(curve="ROC", name="roc_auc")])
    return m


PE = {}
for m in NAMES:
    r = train_one(m, F5, X_tr, y_tr, X_val, y_val, "B28_tmp",
                  save=False, verbose=False)
    pu = np.clip(r["predict"](r["pre"].transform(upd[F5])), EPS, 1 - EPS)
    pe = np.clip(r["predict"](r["pre"].transform(evl[F5])), EPS, 1 - EPS)
    g2 = sm.GLM(y_u, sm.add_constant(logit(pu)),
                family=sm.families.Binomial()).fit()
    PE[m] = expit(g2.params[0] + g2.params[1] * logit(pe))
    print(f"  NHANES {SHORT[m]}: evaluation ROC-AUC"
          f" {roc_auc_score(y_e, pe):.3f}")
dca2 = dca_table(y_e, PE, "NHANES evaluation, M2")
dca = pd.concat([dca1, dca2], ignore_index=True)
dca.to_csv(os.path.join(RES, "b28_dca.csv"), index=False)
print("\n[C, D] Net benefit at threshold probabilities (treat none = 0):")
print(dca.round(4).to_string(index=False))
print("\nB28b finished. Copy everything above and send it.")
