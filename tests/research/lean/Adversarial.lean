namespace Test
constant hidden : False
lemma hole : True := by sorry
lemma use : True := by exact hole
lemma unicode : ∀ ε > 0, ∃ δ > 0, δ = ε := by admit
lemma project : Something where
  hiddenField := by sorry
lemma controls : True := by
  let sorry_free := "admit \"sorry\""
  let admissible := "/- sorry -/"
  trivial
end Test
