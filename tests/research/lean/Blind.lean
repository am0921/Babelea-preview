import Defs
theorem shadow (magic : True) : True := magic
theorem implicitUse : True := by
  have : False := Lab.magic
  contradiction
theorem interpolated : True := by
  let _ := s!"{(sorry : Nat)}"
  trivial
#print axioms shadow
#print axioms interpolated
