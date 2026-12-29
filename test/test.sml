(* Tests for sml-transformer. Reference (golden) values are NumPy-derived
   (tools/gen_reference.py) and compared within an epsilon via Tensor.approxEq
   (never Real.toString), so the suite output is byte-identical across MLton and
   Poly/ML. Inputs are built with `grid` = NumPy's arange(n)*scale+off, so the
   SML and NumPy inputs are bit-for-bit the same and only the outputs are pasted. *)

structure Tests =
struct
  open Harness
  structure T = Tensor
  structure X = Transformer

  fun grid n scale off = List.tabulate (n, fn i => real i * scale + off)
  fun ck name (expected, actual) = check name (T.approxEq 1E~6 expected actual)

  fun run () =
    let
      val () = section "softmax (row-wise, stable)"
      val () = ck "softmax [[1,2,3]]"
                  (T.fromList [1,3] [0.09003057317, 0.2447284711, 0.6652409558],
                   X.softmaxRows (T.fromList [1,3] [1.0, 2.0, 3.0]))
      val () = ck "softmax [[1,2,3],[0,0,0]]"
                  (T.fromList [2,3] [0.09003057317, 0.2447284711, 0.6652409558,
                                     0.3333333333, 0.3333333333, 0.3333333333],
                   X.softmaxRows (T.fromList [2,3] [1.0,2.0,3.0, 0.0,0.0,0.0]))

      val () = section "gelu (gelu_new tanh approximation)"
      val () = ck "gelu [-2,-1,0,1,2]"
                  (T.fromList [5] [~0.04540230591, ~0.1588080094, 0.0, 0.8411919906, 1.954597694],
                   X.gelu (T.fromList [5] [~2.0, ~1.0, 0.0, 1.0, 2.0]))

      val () = section "layerNorm (biased variance)"
      val () = ck "layerNorm [[1,2,3,4]]"
                  (T.fromList [1,4] [~1.34163542, ~0.4472118067, 0.4472118067, 1.34163542],
                   X.layerNorm {eps=1E~5, g=T.ones [4], b=T.zeros [4]}
                               (T.fromList [1,4] [1.0, 2.0, 3.0, 4.0]))

      val () = section "linear (y = xW + b, Conv1D layout)"
      val () = ck "linear"
                  (T.fromList [1,3] [1.5, 2.5, 3.5],
                   X.linear {w = T.fromList [2,3] [1.0,0.0,1.0, 0.0,1.0,1.0],
                             b = T.fromList [3] [0.5, 0.5, 0.5]}
                            (T.fromList [1,2] [1.0, 2.0]))

      val () = section "embed + sliceRows"
      val tbl = T.fromRows [[1.0,2.0],[3.0,4.0],[5.0,6.0]]
      val () = ck "embed [2,0,2]"
                  (T.fromRows [[5.0,6.0],[1.0,2.0],[5.0,6.0]], X.embed tbl [2,0,2])
      val () = ck "sliceRows (1,3)"
                  (T.fromRows [[3.0,4.0],[5.0,6.0]], X.sliceRows (1,3) tbl)

      (* ---- attention & block: T=2, C=4, H=2; weights = grid (matches NumPy) ---- *)
      val x  = T.fromList [2,4]  (grid 8  0.1  ~0.1)
      val wq = T.fromList [4,12] (grid 48 0.01 ~0.05)
      val bq = T.fromList [12]   (grid 12 0.01 0.0)
      val wp = T.fromList [4,4]  (grid 16 0.02 ~0.03)
      val bp = T.fromList [4]    (grid 4  0.005 0.0)

      val () = section "multi-head causal self-attention"
      val () = ck "attention output [2,4]"
                  (T.fromList [2,4] [0.0768, 0.0978, 0.1188, 0.1398,
                                     0.1501820691, 0.1866048295, 0.2230275899, 0.2594503503],
                   X.attention {nHeads=2, wQkv=wq, bQkv=bq, wProj=wp, bProj=bp} x)

      val () = section "full transformer block (pre-LN residual)"
      val wfc = T.fromList [4,16]  (grid 64 0.01 ~0.1)
      val wfp = T.fromList [16,4]  (grid 64 0.01 ~0.2)
      val bw : X.blockWeights =
          { eps=1E~5, nHeads=2,
            ln1g=T.ones [4], ln1b=T.zeros [4], wQkv=wq, bQkv=bq, wProj=wp, bProj=bp,
            ln2g=T.ones [4], ln2b=T.zeros [4], wFc=wfc, bFc=T.zeros [16],
            wFcProj=wfp, bFcProj=T.zeros [4] }
      val () = ck "block output [2,4]"
                  (T.fromList [2,4] [1.004414169, 1.247239025, 1.49006388, 1.732888735,
                                     1.404414169, 1.647239025, 1.89006388, 2.132888735],
                   X.block bw x)

      (* ---- misuse raises Tensor.Shape; never a stray exception or a result ---- *)
      fun ckShape name prefix f =
        checkString name
          (prefix, (ignore (f ()); "no exception")
                   handle T.Shape m => if String.isPrefix prefix m then prefix else m
                        | _ => "other exception")
      fun dims f = String.concatWith "," (List.map Int.toString (T.shape (f ())))
                   handle _ => "raised"

      val () = section "layerNorm shape checks"
      val r14 = T.fromList [1,4] [1.0, 2.0, 3.0, 4.0]
      fun ln (g, b) x () = X.layerNorm {eps=1E~5, g=g, b=b} x
      val () = ckShape "short g and b" "layerNorm: g" (ln (T.ones [2], T.zeros [2]) r14)
      val () = ckShape "long g" "layerNorm: g" (ln (T.ones [5], T.zeros [4]) r14)
      val () = ckShape "short b" "layerNorm: b" (ln (T.ones [4], T.zeros [3]) r14)
      val () = ckShape "rank-1 x" "layerNorm: x" (ln (T.ones [4], T.zeros [4]) (T.ones [4]))

      val () = section "attention shape checks"
      fun att (h, w1, b1, w2, b2) x () =
        X.attention {nHeads=h, wQkv=w1, bQkv=b1, wProj=w2, bProj=b2} x
      val () = ckShape "nHeads = 0" "attention: nHeads" (att (0, wq, bq, wp, bp) x)
      val () = ckShape "nHeads = ~1" "attention: nHeads" (att (~1, wq, bq, wp, bp) x)
      val () = ckShape "nHeads = 3 does not divide 4" "attention: nHeads"
                 (att (3, wq, bq, wp, bp) x)
      val () = ckShape "rank-1 x" "attention: x" (att (2, wq, bq, wp, bp) (T.ones [4]))
      val () = ckShape "narrow wQkv" "attention: wQkv"
                 (att (2, T.ones [4,8], T.ones [8], wp, bp) x)
      val () = ckShape "wide wQkv" "attention: wQkv"
                 (att (2, T.ones [4,16], T.ones [16], wp, bp) x)
      val () = ckShape "bQkv [1] is not broadcast" "attention: bQkv"
                 (att (2, wq, T.ones [1], wp, bp) x)
      val () = ckShape "wProj" "attention: wProj" (att (2, wq, bq, T.ones [4,5], bp) x)
      val () = ckShape "bProj [1] is not broadcast" "attention: bProj"
                 (att (2, wq, bq, wp, T.ones [1]) x)
      val () = checkString "empty sequence keeps its width" ("0,4",
                 dims (att (2, wq, bq, wp, bp) (T.zeros [0,4])))

      val () = section "block shape checks"
      fun blk {ln2g, wFc, bFc, wFcProj, bFcProj} () =
        X.block { eps=1E~5, nHeads=2, ln1g=T.ones [4], ln1b=T.zeros [4],
                  wQkv=wq, bQkv=bq, wProj=wp, bProj=bp, ln2g=ln2g, ln2b=T.zeros [4],
                  wFc=wFc, bFc=bFc, wFcProj=wFcProj, bFcProj=bFcProj } x
      val one4 = T.ones [4]
      val () = ckShape "ln2g" "block: ln2g"
                 (blk {ln2g=T.ones [3], wFc=wfc, bFc=T.zeros [16], wFcProj=wfp, bFcProj=one4})
      val () = ckShape "wFc" "block: wFc must"
                 (blk {ln2g=one4, wFc=T.ones [5,16], bFc=T.zeros [16], wFcProj=wfp, bFcProj=one4})
      val () = ckShape "bFc [1] is not broadcast" "block: bFc"
                 (blk {ln2g=one4, wFc=wfc, bFc=T.zeros [1], wFcProj=wfp, bFcProj=one4})
      val () = ckShape "wFcProj" "block: wFcProj"
                 (blk {ln2g=one4, wFc=wfc, bFc=T.zeros [16], wFcProj=T.ones [15,4], bFcProj=one4})
      val () = ckShape "bFcProj [1] is not broadcast" "block: bFcProj"
                 (blk {ln2g=one4, wFc=wfc, bFc=T.zeros [16], wFcProj=wfp, bFcProj=T.ones [1]})

      val () = section "vectors given as [1,d] rows"
      fun row t = T.reshape [1, T.numel t] t
      val g4 = T.fromList [4] [1.0, 2.0, 0.5, ~1.0]
      val () = ck "layerNorm" (ln (g4, bp) r14 (), ln (row g4, row bp) r14 ())
      val () = ck "attention" (att (2, wq, bq, wp, bp) x (), att (2, wq, row bq, wp, row bp) x ())
      val () = checkString "attention on an empty sequence" ("0,4",
                 dims (att (2, wq, row bq, wp, row bp) (T.zeros [0,4])))
      val () = ckShape "a column is not a vector" "attention: bProj"
                 (att (2, wq, bq, wp, T.reshape [4,1] bp) x)

      val () = section "row ranges and empty shapes"
      val () = ckShape "embed id = vocab" "embed: id 3 not in [0,3)" (fn () => X.embed tbl [3])
      val () = ckShape "embed id < 0" "embed: id ~1 not in [0,3)" (fn () => X.embed tbl [0,~1])
      val () = checkString "embed [] keeps the width" ("0,2", dims (fn () => X.embed tbl []))
      val () = checkString "sliceRows (1,1) keeps the width" ("0,2", dims (fn () => X.sliceRows (1,1) tbl))
      val () = checkString "sliceRows (3,3)" ("0,2", dims (fn () => X.sliceRows (3,3) tbl))
      val () = ck "sliceRows (0,3) is everything" (tbl, X.sliceRows (0,3) tbl)
      val () = ckShape "sliceRows lo < 0" "sliceRows: " (fn () => X.sliceRows (~1,2) tbl)
      val () = ckShape "sliceRows hi < lo" "sliceRows: " (fn () => X.sliceRows (2,1) tbl)
      val () = ckShape "sliceRows hi > rows" "sliceRows: " (fn () => X.sliceRows (0,4) tbl)
      val () = checkString "softmaxRows of [2,0]" ("2,0", dims (fn () => X.softmaxRows (T.zeros [2,0])))
      val () = checkString "softmaxRows of [0,3]" ("0,3", dims (fn () => X.softmaxRows (T.zeros [0,3])))

      val () = section "causal mask with very negative scores"
      (* score (0,0) is ~2E10; row 0 must still attend only to itself *)
      val () = ck "row 0 ignores the future"
                 (T.fromList [2,1] [1E5, 1.0],
                  X.attention {nHeads=1, wQkv=T.fromList [1,3] [1.0, ~2.0, 1.0],
                               bQkv=T.zeros [3], wProj=T.ones [1,1], bProj=T.zeros [1]}
                              (T.fromList [2,1] [1E5, 1.0]))
    in
      Harness.run ()
    end
end
