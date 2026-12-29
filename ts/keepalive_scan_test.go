package ts

import (
	"bytes"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// The scan reads this package's source and finds every C call that is given the
// handle of a Go owner without a runtime.KeepAlive of that owner after it. The
// tests in keepalive_test.go show what the missing line does; this shows that
// no wrapper, generated or written by hand, lacks it.

// finalizers free the handle themselves, so there is nothing to keep.
var finalizers = map[string]bool{"freeCTensor": true, "freeCScalar": true}

// scanKeepAlive returns one line for each owner that a C call can lose, and the
// number of handles it followed into a C call.
func scanKeepAlive(name string, src []byte) (findings []string, followed int, err error) {
	fset := token.NewFileSet()
	file, err := parser.ParseFile(fset, name, src, 0)
	if err != nil {
		return nil, 0, err
	}
	for _, d := range file.Decls {
		fn, ok := d.(*ast.FuncDecl)
		if !ok || fn.Body == nil || finalizers[fn.Name.Name] {
			continue
		}
		s := &funcScan{ranges: map[*ast.Object]*ast.RangeStmt{}}
		s.read(fn.Body)
		for _, h := range s.handles {
			calls, lost := s.follow(h)
			owner := s.owner(h.X)
			at := fmt.Sprintf("%s:%d %s", name, fset.Position(h.Pos()).Line, fn.Name.Name)
			if lost {
				findings = append(findings, at+": a handle is stored and no C call after it is seen to use it")
				continue
			}
			if len(calls) == 0 {
				if s.givenAway(h) {
					findings = append(findings, at+": a handle is given to a function that the scan does not read")
				}
				continue
			}
			followed++
			if owner == nil {
				findings = append(findings, at+": the owner of a handle is not a local name")
				continue
			}
			if s.replacedAfter(h, owner.Obj) {
				findings = append(findings, fmt.Sprintf("%s: %s is given another value after its handle is read", at, owner.Name))
			}
			for _, c := range calls {
				if !s.keptAfter(c, owner.Obj) {
					findings = append(findings, fmt.Sprintf("%s: %s is not kept alive after lib.%s", at, owner.Name, libName(c)))
				}
			}
		}
	}
	return findings, followed, nil
}

// funcScan holds what one function's body says about its handles.
type funcScan struct {
	path    []ast.Node // from the body to the node being read
	ranges  map[*ast.Object]*ast.RangeStmt
	handles []*ast.SelectorExpr // reads of .ctensor and .cscalar
	paths   map[ast.Node][]ast.Node
	calls   []*ast.CallExpr // calls of lib.X
	flows   []flow
}

// flow is an assignment: what is read in from reaches the names in to.
type flow struct {
	from []ast.Expr
	to   []ast.Expr
}

func (s *funcScan) read(body *ast.BlockStmt) {
	s.paths = map[ast.Node][]ast.Node{}
	written := map[ast.Expr]bool{}
	ast.Inspect(body, func(n ast.Node) bool {
		if n == nil {
			s.path = s.path[:len(s.path)-1]
			return true
		}
		s.path = append(s.path, n)
		switch n := n.(type) {
		case *ast.RangeStmt:
			if v, ok := n.Value.(*ast.Ident); ok && v.Obj != nil {
				s.ranges[v.Obj] = n
				s.flows = append(s.flows, flow{[]ast.Expr{n.X}, []ast.Expr{v}})
			}
		case *ast.AssignStmt:
			for _, l := range n.Lhs {
				written[l] = true
			}
			s.flows = append(s.flows, flow{n.Rhs, n.Lhs})
		case *ast.ValueSpec:
			var to []ast.Expr
			for _, id := range n.Names {
				to = append(to, id)
			}
			s.flows = append(s.flows, flow{n.Values, to})
		case *ast.SelectorExpr:
			if (n.Sel.Name == "ctensor" || n.Sel.Name == "cscalar") && !written[n] {
				s.handles = append(s.handles, n)
				s.paths[n] = append([]ast.Node(nil), s.path...)
			}
		case *ast.CallExpr:
			if libName(n) != "" {
				s.calls = append(s.calls, n)
				s.paths[n] = append([]ast.Node(nil), s.path...)
			}
		}
		return true
	})
}

// follow returns the C calls that a handle reaches, directly or through locals.
// lost says that it was stored in a local that no C call after it uses.
func (s *funcScan) follow(h *ast.SelectorExpr) (calls []*ast.CallExpr, lost bool) {
	for _, c := range s.calls {
		if within(c, h) {
			return []*ast.CallExpr{c}, false
		}
	}
	held := map[*ast.Object]bool{}
	for grew := true; grew; {
		grew = false
		for _, f := range s.flows {
			reached := false
			for _, e := range f.from {
				reached = reached || within(e, h) || names(e, held)
			}
			if !reached {
				continue
			}
			for _, e := range f.to {
				if id := root(e); id != nil && id.Obj != nil && !held[id.Obj] {
					held[id.Obj], grew = true, true
				}
			}
		}
	}
	if len(held) == 0 {
		return nil, false
	}
	after := false
	for _, c := range s.calls {
		if c.Pos() < h.Pos() {
			continue
		}
		after = true
		for _, a := range c.Args {
			if names(a, held) {
				calls = append(calls, c)
				break
			}
		}
	}
	return calls, after && len(calls) == 0
}

// givenAway reports whether a handle is an argument of a call. Its conversion to
// an unsafe.Pointer is not one.
func (s *funcScan) givenAway(h *ast.SelectorExpr) bool {
	for _, n := range s.paths[h] {
		if c, ok := n.(*ast.CallExpr); ok && selector(c.Fun, "unsafe") != "Pointer" {
			return true
		}
	}
	return false
}

// replacedAfter reports whether the owner's name is assigned after the handle is
// read: a KeepAlive of that name would then keep something else.
func (s *funcScan) replacedAfter(h *ast.SelectorExpr, owner *ast.Object) bool {
	for _, f := range s.flows {
		for _, e := range f.to {
			if id, ok := e.(*ast.Ident); ok && id.Obj == owner && id.Pos() > h.Pos() {
				return true
			}
		}
	}
	return false
}

// owner is the name that holds a handle's Go owner: the ranged slice for a
// handle read from a loop's variable.
func (s *funcScan) owner(e ast.Expr) *ast.Ident {
	id := root(e)
	if id == nil || id.Obj == nil {
		return nil
	}
	if r := s.ranges[id.Obj]; r != nil {
		return s.owner(r.X)
	}
	return id
}

// keptAfter reports whether a statement after the call's keeps the owner, or
// each element of it, alive.
func (s *funcScan) keptAfter(call *ast.CallExpr, owner *ast.Object) bool {
	kept := false
	for _, n := range s.paths[call] {
		var list []ast.Stmt
		switch n := n.(type) {
		case *ast.BlockStmt:
			list = n.List
		case *ast.CaseClause:
			list = n.Body
		}
		for _, st := range list {
			if st.Pos() <= call.Pos() {
				continue
			}
			ast.Inspect(st, func(n ast.Node) bool {
				c, ok := n.(*ast.CallExpr)
				if !ok || len(c.Args) != 1 || selector(c.Fun, "runtime") != "KeepAlive" {
					return true
				}
				// tensors[0] or x.f would keep only a part.
				if id, ok := c.Args[0].(*ast.Ident); ok {
					if o := s.owner(id); o != nil && o.Obj == owner {
						kept = true
					}
				}
				return true
			})
		}
	}
	return kept
}

// root is the name an expression starts from: x in x.f, x[i], *x, &x, x.(T).
func root(e ast.Expr) *ast.Ident {
	switch e := e.(type) {
	case *ast.Ident:
		return e
	case *ast.SelectorExpr:
		return root(e.X)
	case *ast.IndexExpr:
		return root(e.X)
	case *ast.StarExpr:
		return root(e.X)
	case *ast.ParenExpr:
		return root(e.X)
	case *ast.UnaryExpr:
		return root(e.X)
	case *ast.TypeAssertExpr:
		return root(e.X)
	}
	return nil
}

func within(outer, inner ast.Node) bool {
	return outer.Pos() <= inner.Pos() && inner.End() <= outer.End()
}

// names reports whether e uses one of the held names. What a C call returns is
// a new handle, so a call to lib is not looked into.
func names(e ast.Expr, held map[*ast.Object]bool) bool {
	found := false
	ast.Inspect(e, func(n ast.Node) bool {
		if c, ok := n.(*ast.CallExpr); ok && libName(c) != "" {
			return false
		}
		if id, ok := n.(*ast.Ident); ok && id.Obj != nil && held[id.Obj] {
			found = true
		}
		return true
	})
	return found
}

func selector(e ast.Expr, pkg string) string {
	if s, ok := e.(*ast.SelectorExpr); ok {
		if id, ok := s.X.(*ast.Ident); ok && id.Name == pkg && id.Obj == nil {
			return s.Sel.Name
		}
	}
	return ""
}

func libName(c *ast.CallExpr) string { return selector(c.Fun, "lib") }

func TestKeepAliveScan_EveryWrapper(t *testing.T) {
	files, err := filepath.Glob("*.go")
	if err != nil {
		t.Fatal(err)
	}
	followed := 0
	var findings []string
	for _, name := range files {
		src, err := os.ReadFile(name)
		if err != nil {
			t.Fatal(err)
		}
		if strings.HasSuffix(name, "_test.go") || !bytes.Contains(src, []byte("lib.")) {
			continue
		}
		found, n, err := scanKeepAlive(name, src)
		if err != nil {
			t.Fatal(err)
		}
		findings = append(findings, found...)
		followed += n
	}
	if followed == 0 {
		t.Fatal("the scan followed no handle into a C call: it is not reading the wrappers")
	}
	t.Logf("%d handles followed into a C call", followed)
	if len(findings) == 0 {
		return
	}
	perFile := map[string]int{}
	for _, f := range findings {
		name, _, _ := strings.Cut(f, ":")
		if perFile[name]++; perFile[name] <= 40 {
			t.Log(f)
		}
	}
	t.Errorf("%d C calls can lose an owner, by file: %v", len(findings), perFile)
}

// Each source is a wrapper of one shape with its keep-alive lines in place.
var keepAliveShapes = []struct{ name, src string }{
	{"receiver, argument and scalar", `
func (ts *Tensor) F(other *Tensor, v *Scalar) error {
	lib.Atg(ptr, ts.ctensor, other.ctensor, v.cscalar)
	runtime.KeepAlive(ts)
	runtime.KeepAlive(other)
	runtime.KeepAlive(v)
	if err := TorchErr(); err != nil {
		return err
	}
	lib.AtFree(*ptr)
	return nil
}`},
	{"two calls", `
func (ts *Tensor) F() int {
	dim := lib.AtDim(ts.ctensor)
	if dim < 0 {
		return 0
	}
	lib.AtShape(ts.ctensor, dim)
	runtime.KeepAlive(ts)
	return dim
}`},
	{"a list, by its slice", `
func F(as []*Tensor, bs []*Tensor) {
	var ca []lib.Ctensor
	for _, t := range as {
		ca = append(ca, t.ctensor)
	}
	var cb []lib.Ctensor
	for _, t := range bs {
		cb = append(cb, t.ctensor)
	}
	lib.Atg(ca, len(as), cb, len(bs))
	runtime.KeepAlive(as)
	runtime.KeepAlive(bs)
}`},
	{"a list, by its elements", `
func F(as []*Tensor) {
	var ca []lib.Ctensor
	for _, t := range as {ca = append(ca, t.ctensor)}
	lib.Atg(ca, len(as))
	for _, t := range as {
		runtime.KeepAlive(t)
	}
}`},
	{"a list of named tensors", `
func F(named []NamedTensor) {
	var cs []lib.Ctensor
	for _, n := range named {
		cs = append(cs, n.Tensor.ctensor)
	}
	lib.AtSaveMulti(cs)
	runtime.KeepAlive(named)
}`},
	{"locals and their addresses", `
func F(tensors, inputs []*Tensor) {
	ct := tensors[0].ctensor
	ci := inputs[0].ctensor
	pt := (*lib.Ctensor)(unsafe.Pointer(&ct))
	pi := (*lib.Ctensor)(unsafe.Pointer(&ci))
	lib.AtRunBackward(pt, len(tensors), pi, len(inputs))
	runtime.KeepAlive(tensors)
	runtime.KeepAlive(inputs)
}`},
	{"a case of a switch", `
func (iv *IValue) F() {
	switch iv.name {
	case "Tensor":
		c := lib.AtiTensor(iv.value.(*Tensor).ctensor)
		runtime.KeepAlive(iv)
		use(c)
	case "TensorList":
		var vals []*Tensor = iv.value.([]*Tensor)
		var cvals []lib.Ctensor
		for _, i := range vals {
			cvals = append(cvals, i.ctensor)
		}
		lib.AtiTensorList(cvals)
		runtime.KeepAlive(vals)
	case "Dict":
		var cvals []lib.Civalue
		lib.AtiGenericDict(cvals)
	}
}`},
}

func scanShape(t *testing.T, lines []string) []string {
	t.Helper()
	found, followed, err := scanKeepAlive("shape.go", []byte("package ts\n"+strings.Join(lines, "\n")))
	if err != nil {
		t.Fatal(err)
	}
	if followed == 0 {
		t.Fatal("the scan followed no handle into a C call")
	}
	return found
}

// Every shape passes as written. It is found with any one keep-alive line taken
// out, or moved to the top of the function, before the call.
func TestKeepAliveScan_Shapes(t *testing.T) {
	for _, shape := range keepAliveShapes {
		lines := strings.Split(strings.TrimSpace(shape.src), "\n")
		if found := scanShape(t, lines); len(found) != 0 {
			t.Errorf("%s: found in a kept wrapper: %v", shape.name, found)
		}
		for i, line := range lines {
			if !strings.Contains(line, "runtime.KeepAlive(") {
				continue
			}
			out := append(append([]string(nil), lines[:i]...), lines[i+1:]...)
			if len(scanShape(t, out)) == 0 {
				t.Errorf("%s: not found without %q", shape.name, strings.TrimSpace(line))
			}
			moved := append([]string{out[0], line}, out[1:]...)
			if len(scanShape(t, moved)) == 0 {
				t.Errorf("%s: not found with %q before the call", shape.name, strings.TrimSpace(line))
			}
		}
	}
}

// Lines that look like a keep-alive and protect nothing, or only a part.
func TestKeepAliveScan_WrongKeepAlive(t *testing.T) {
	const list = `func F(as []*Tensor) {
	var ca []lib.Ctensor
	for _, t := range as {
		ca = append(ca, t.ctensor)
		%s
	}
	lib.Atg(ca)
	%s
}`
	for _, c := range []struct{ name, src string }{
		{"the loop variable, while gathering", fmt.Sprintf(list, "runtime.KeepAlive(t)", "")},
		{"one element", fmt.Sprintf(list, "", "runtime.KeepAlive(as[0])")},
		{"the handles", fmt.Sprintf(list, "", "runtime.KeepAlive(ca)")},
		{"another name", "func F(a, b *Tensor) {\n\tlib.Atg(a.ctensor)\n\truntime.KeepAlive(b)\n}"},
		{"another tensor under the same name", "func F(a, b *Tensor) {\n\tc := a.ctensor\n\ta = b\n\tlib.Atg(c)\n\truntime.KeepAlive(a)\n}"},
		{"nothing after a returned call", "func F(a *Tensor) int {\n\treturn lib.AtDim(a.ctensor)\n}"},
	} {
		if len(scanShape(t, strings.Split(c.src, "\n"))) == 0 {
			t.Errorf("%s: not found", c.name)
		}
	}
}

func TestKeepAliveScan_NothingToKeep(t *testing.T) {
	for name, src := range map[string]string{
		"a finalizer":           "func freeCTensor(ts *Tensor) {\n\tlib.AtFree(ts.ctensor)\n}",
		"no handle":             "func F() {\n\tlib.AtManualSeed(1)\n}",
		"a handle handed out":   "func (ts *Tensor) F() unsafe.Pointer {\n\treturn unsafe.Pointer(ts.ctensor)\n}",
		"a handle that is set":  "func F() {\n\tc := lib.AtNewTensor()\n\tx.ctensor = c\n}",
		"a call in a comment":   "func F() {\n\t// lib.Atg(ts.ctensor)\n}",
		"an empty function":     "func F() {}",
		"a function in C alone": "func F()",
	} {
		found, followed, err := scanKeepAlive("shape.go", []byte("package ts\n"+src))
		if err != nil {
			t.Fatal(err)
		}
		if len(found) != 0 || followed != 0 {
			t.Errorf("%s: %d followed, found %v", name, followed, found)
		}
	}
}

// A C call behind another function is out of the scan's sight, so the handle's
// way there is what it names.
func TestKeepAliveScan_HandleGivenAway(t *testing.T) {
	for name, body := range map[string]string{
		"an argument": "helper(a.ctensor)",
		"a list":      "var l []lib.Ctensor\n\tl = append(l, a.ctensor)\n\thelper(l)",
	} {
		src := "package ts\nfunc F(a *Tensor) {\n\t" + body + "\n\truntime.KeepAlive(a)\n}"
		found, _, err := scanKeepAlive("shape.go", []byte(src))
		if err != nil {
			t.Fatal(err)
		}
		if len(found) != 1 || !strings.Contains(found[0], "given to a function") {
			t.Errorf("%s: got %v, want the handle named", name, found)
		}
	}
}

func TestKeepAliveScan_HandleOutOfSight(t *testing.T) {
	src := "package ts\nfunc F(a *Tensor) {\n\tc := a.ctensor\n\tstore(c)\n\tlib.AtRun()\n\truntime.KeepAlive(a)\n}"
	found, _, err := scanKeepAlive("shape.go", []byte(src))
	if err != nil {
		t.Fatal(err)
	}
	if len(found) != 1 || !strings.Contains(found[0], "no C call after it is seen to use it") {
		t.Errorf("got %v, want the stored handle named", found)
	}
}
