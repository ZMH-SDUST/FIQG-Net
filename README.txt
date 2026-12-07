1. 训练 FGSRQA （我们提出的IQA方法）：
	python Fidelity_gatedSRQ.py
	里面调用了ISRGen-QA数据集，得到的log和pth存在save_dir(Fildelity_gate_02gatelatest。命名规则：Fidelity_gate代表IQA方法，02gate代表mos = 1+(mos_struct-1)*(0.8+0.2*gate))
	
2. 优化方法，以CAMixerSR为例：
下载安装CAMixerSR, 里面优化调用的损失函数在你所用环境下的basicsr库中，例如envs/py38/Lib/site_packages/basicsr
需要修改basicsr/losses/basic_loss.py
这里我给出了basicsr文件夹

修改basic_loss里面的损失为自己需要的带IQA loss的损失后：
 python codes/basicsr/train.py -opt C:/D/ImageSR/CAMixerSR-main/codes/options/train/train_example.yml 
即可进行SR优化训练

3. 最后我给出了Calculate_metric.py
用来计算优化后的SR图像与ref的各种指标，（PS:里面的PBAN部分可以注释掉）
