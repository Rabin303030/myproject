import data_manager
import xor_model



if __name__ == "__main__":
    # TODO: 1. 获取数据
    x_data, y_data = data_manager.get_xy_data()
    # TODO: 2. 训练网络
    model = xor_model.XORModel()
    model.train(x_data, y_data)
    # TODO: 3. 保存参数
    model.model.save("./model/xor_model.tf")




