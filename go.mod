module github.com/aixfoundry/goyolo

go 1.27

require (
	github.com/aixfoundry/gotorch v0.5.1-0.20261223213758-58fa61cef66d
	golang.org/x/image v0.18.0
)

require github.com/ebitengine/purego v0.11.3 // indirect

// 本地开发：指向同工作区的 gotorch checkout（远端 175 同布局）
replace github.com/aixfoundry/gotorch => ../gotorch
