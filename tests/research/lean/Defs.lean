namespace Lab
axiom magic : False
theorem lem_sorry : True := by sorry
def sorry_free (α : Type) := α
def admissible : String := "sorry admit sorryAx"
theorem nested : True := by
  /- fake /- sorry -/ admit -/
  -- sorry
  trivial
theorem term : True := True.intro
theorem missing : True := by admit
theorem escaped : True := sorryAx True false
opaque sealed : Nat
abbrev UnitAlias := Unit
structure Point where
  x : Nat
inductive Shade where
  | blue
class Sized (α : Type) where
  size : α → Nat
section Bounds
theorem delta : ∀ ε : Nat, ε > 0 → ∃ δ : Nat, δ > 0 := by
  intro ε positive
  exact ⟨ε, positive⟩
example : True := by trivial
end Bounds
theorem compiled : 1 + 1 = 2 := by native_decide
@[extern "waveH"]
def external : Nat := 0
def impl : Nat := 0
@[implemented_by impl] def stub : Nat := 0
end Lab
