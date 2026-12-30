(* transformer.sml -- transformer building blocks on sml-tensor.

   Pure `+ - * /` plus Math.tanh/exp/sqrt (both compilers' libm), so results are
   byte-identical across MLton and Poly/ML. Attention/block follow GPT-2: HF
   Conv1D linear (y = x@W + b), split heads by columns, scaled dot-product with a
   causal mask, row softmax, concat heads, pre-LayerNorm residual, gelu_new MLP. *)

structure Transformer :> TRANSFORMER =
struct
  type t = Tensor.t

  fun mapi f xs =
      let fun go (_, []) = [] | go (i, x :: r) = f (i, x) :: go (i + 1, r)
      in go (0, xs) end

  (* ---- shape checks: every misuse raises Tensor.Shape ---- *)
  fun shapeStr s = "[" ^ String.concatWith "," (List.map Int.toString s) ^ "]"

  (* the two dimensions of a rank-2 tensor *)
  fun dims2 what t =
      case Tensor.shape t of
          [n, d] => (n, d)
        | s => raise Tensor.Shape (what ^ " must be rank 2, got " ^ shapeStr s)

  fun expectShape what want t =
      let val got = Tensor.shape t
      in if got = want then ()
         else raise Tensor.Shape (what ^ " must have shape " ^ shapeStr want
                                  ^ ", got " ^ shapeStr got) end

  (* a vector of n: shape [n], or the row [1, n], which broadcasts the same way *)
  fun expectVector what n t =
      if Tensor.shape t = [1, n] then () else expectShape what [n] t

  (* Build a [length rows, d] tensor. Unlike Tensor.fromRows this keeps the
     width d when there are no rows. *)
  fun ofRows d rows = Tensor.fromList [length rows, d] (List.concat rows)

  fun embed table ids =
      let val (n, d) = dims2 "embed: table" table
          val rows = Tensor.toRows table
          fun row i =
              if i >= 0 andalso i < n then List.nth (rows, i)
              else raise Tensor.Shape ("embed: id " ^ Int.toString i ^ " not in [0,"
                                       ^ Int.toString n ^ ")")
      in ofRows d (List.map row ids) end

  fun sliceRows (lo, hi) x =
      let val (n, d) = dims2 "sliceRows: x" x
      in if 0 <= lo andalso lo <= hi andalso hi <= n
         then ofRows d (List.take (List.drop (Tensor.toRows x, lo), hi - lo))
         else raise Tensor.Shape ("sliceRows: range [" ^ Int.toString lo ^ ","
                                  ^ Int.toString hi ^ ") not within [0,"
                                  ^ Int.toString n ^ ")") end

  (* numerically-stable softmax over each row *)
  fun softmaxRow [] = []
    | softmaxRow (xs as x0 :: rest) =
      let val m = List.foldl Real.max x0 rest
          val es = List.map (fn v => Math.exp (v - m)) xs
          val s = List.foldl op+ 0.0 es
      in List.map (fn e => e / s) es end
  fun softmaxRows x =
      let val (_, d) = dims2 "softmaxRows: x" x
      in ofRows d (List.map softmaxRow (Tensor.toRows x)) end

  (* GELU: GPT-2 gelu_new tanh approximation *)
  val geluC = Math.sqrt (2.0 / Math.pi)
  fun geluScalar v = 0.5 * v * (1.0 + Math.tanh (geluC * (v + 0.044715 * v * v * v)))
  fun gelu x = Tensor.map geluScalar x

  (* LayerNorm over the last axis, per row, biased variance *)
  fun zip3 (v :: vs, g :: gs, b :: bs) f = f (v, g, b) :: zip3 (vs, gs, bs) f
    | zip3 _ _ = []
  fun layerNorm {eps, g, b} x =
      let val (_, width) = dims2 "layerNorm: x" x
          val () = expectVector "layerNorm: g" width g
          val () = expectVector "layerNorm: b" width b
          val gr = Tensor.toList g
          val br = Tensor.toList b
          fun normRow row =
              let val d  = real (length row)
                  val mu = (List.foldl op+ 0.0 row) / d
                  val vr = (List.foldl (fn (v, s) => s + (v - mu) * (v - mu)) 0.0 row) / d
                  val inv = 1.0 / Math.sqrt (vr + eps)
              in zip3 (row, gr, br) (fn (v, gi, bi) => (v - mu) * inv * gi + bi) end
      in ofRows width (List.map normRow (Tensor.toRows x)) end

  (* affine linear, HF Conv1D layout: y = x@w + b (b broadcasts over rows) *)
  fun linear {w, b} x = Tensor.add (Tensor.matmul x w) b

  (* column slice / horizontal concat on rank-2 tensors *)
  fun colSlice (lo, hi) x =
      ofRows (hi - lo)
        (List.map (fn row => List.take (List.drop (row, lo), hi - lo)) (Tensor.toRows x))
  fun hconcat width ts =
      let val rls = List.map Tensor.toRows ts
          fun go rls = if List.all List.null rls then []
                       else List.concat (List.map hd rls) :: go (List.map tl rls)
      in ofRows width (go rls) end

  (* Row softmax of a [T, T] score matrix over positions j <= i only; future
     positions get weight 0 whatever their score. *)
  fun causalSoftmax s =
      let val (n, _) = dims2 "causalSoftmax: scores" s
          fun row (i, r) =
              softmaxRow (List.take (r, i + 1)) @ List.tabulate (n - i - 1, fn _ => 0.0)
      in ofRows n (mapi row (Tensor.toRows s)) end

  fun attention {nHeads, wQkv, bQkv, wProj, bProj} x =
      let val (_, C) = dims2 "attention: x" x
          val () = if nHeads >= 1 andalso C mod nHeads = 0 then ()
                   else raise Tensor.Shape
                          ("attention: nHeads = " ^ Int.toString nHeads
                           ^ " must be positive and divide the width "
                           ^ Int.toString C)
          val () = expectShape "attention: wQkv" [C, 3 * C] wQkv
          val () = expectVector "attention: bQkv" (3 * C) bQkv
          val () = expectShape "attention: wProj" [C, C] wProj
          val () = expectVector "attention: bProj" C bProj
          val hdim = C div nHeads
          val qkv  = linear {w = wQkv, b = bQkv} x
          val q = colSlice (0, C) qkv
          val k = colSlice (C, 2 * C) qkv
          val v = colSlice (2 * C, 3 * C) qkv
          val sc = 1.0 / Math.sqrt (real hdim)
          fun head h =
              let val lo = h * hdim
                  val qh = colSlice (lo, lo + hdim) q
                  val kh = colSlice (lo, lo + hdim) k
                  val vh = colSlice (lo, lo + hdim) v
                  val scores = Tensor.scale sc (Tensor.matmul qh (Tensor.transpose kh))
                  val attn   = causalSoftmax scores
              in Tensor.matmul attn vh end
      in linear {w = wProj, b = bProj} (hconcat C (List.tabulate (nHeads, head))) end

  type blockWeights =
    { eps : real, nHeads : int,
      ln1g : t, ln1b : t, wQkv : t, bQkv : t, wProj : t, bProj : t,
      ln2g : t, ln2b : t, wFc : t, bFc : t, wFcProj : t, bFcProj : t }

  fun block {eps, nHeads, ln1g, ln1b, wQkv, bQkv, wProj, bProj,
             ln2g, ln2b, wFc, bFc, wFcProj, bFcProj} x =
      let val (_, C) = dims2 "block: x" x
          val (_, m) = dims2 "block: wFc" wFc
          val () = expectVector "block: ln1g" C ln1g
          val () = expectVector "block: ln1b" C ln1b
          val () = expectVector "block: ln2g" C ln2g
          val () = expectVector "block: ln2b" C ln2b
          val () = expectShape "block: wFc" [C, m] wFc
          val () = expectVector "block: bFc" m bFc
          val () = expectShape "block: wFcProj" [m, C] wFcProj
          val () = expectVector "block: bFcProj" C bFcProj
          val a = Tensor.add x
                    (attention {nHeads = nHeads, wQkv = wQkv, bQkv = bQkv,
                                wProj = wProj, bProj = bProj}
                               (layerNorm {eps = eps, g = ln1g, b = ln1b} x))
          val m = linear {w = wFcProj, b = bFcProj}
                    (gelu (linear {w = wFc, b = bFc}
                                  (layerNorm {eps = eps, g = ln2g, b = ln2b} a)))
      in Tensor.add a m end
end
